use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{mpsc, Mutex};
use tracing::debug;

use crate::ipc::{InboundEnvelope, RoomMessageEvent, SenderInfo};

const MAX_EMITTED_CACHE: usize = 10_000;

#[derive(Debug, Clone)]
pub struct DecryptedMessagePart {
    pub receiver_account_id: String,
    pub event_id: String,
    pub room_id: String,
    pub is_direct: bool,
    pub sender: SenderInfo,
    pub mentions: Vec<String>,
    pub reply_to_event_id: Option<String>,
    pub msg_type: String,
    pub body: String,
    pub media_local_path: Option<String>,
    pub timestamp_ms: u64,
}

#[derive(Debug)]
struct PendingEvent {
    event: RoomMessageEvent,
    seen_accounts: HashSet<String>,
}

/// Bounded FIFO deduplication set for recently emitted event IDs.
#[derive(Debug)]
struct EmittedCache {
    max_size: usize,
    set: HashSet<String>,
    order: VecDeque<String>,
}

impl EmittedCache {
    fn new(max_size: usize) -> Self {
        Self {
            max_size: max_size.max(1),
            set: HashSet::new(),
            order: VecDeque::new(),
        }
    }

    fn contains(&self, event_id: &str) -> bool {
        self.set.contains(event_id)
    }

    fn insert(&mut self, event_id: String) {
        if self.set.insert(event_id.clone()) {
            self.order.push_back(event_id);
            while self.order.len() > self.max_size {
                if let Some(oldest) = self.order.pop_front() {
                    self.set.remove(&oldest);
                }
            }
        }
    }
}

fn sender_localpart(user_id: &str) -> &str {
    user_id
        .trim_start_matches('@')
        .split(':')
        .next()
        .unwrap_or(user_id)
}

fn is_fallback_display_name(user_id: &str, display_name: &str) -> bool {
    let trimmed = display_name.trim();
    trimmed.is_empty()
        || trimmed == user_id
        || trimmed == sender_localpart(user_id)
        || (trimmed.starts_with('@') && trimmed.contains(':'))
}

/// 150ms sliding-window deduplicator across hot-pool Matrix accounts.
///
/// When N accounts decrypt the same `event_id` within `window_ms`, they are
/// collapsed into a single `room.message` IPC event containing `visible_to`.
pub struct DedupAggregator {
    window: Duration,
    outbound_tx: mpsc::Sender<InboundEnvelope>,
    pending: Arc<Mutex<HashMap<String, PendingEvent>>>,
    /// Recently emitted event_ids to drop late straggler duplicates.
    emitted: Arc<Mutex<EmittedCache>>,
}

impl DedupAggregator {
    pub fn new(window_ms: u64, outbound_tx: mpsc::Sender<InboundEnvelope>) -> Self {
        Self {
            window: Duration::from_millis(window_ms),
            outbound_tx,
            pending: Arc::new(Mutex::new(HashMap::new())),
            emitted: Arc::new(Mutex::new(EmittedCache::new(MAX_EMITTED_CACHE))),
        }
    }

    pub async fn ingest(&self, part: DecryptedMessagePart) {
        let event_id = part.event_id.clone();

        if self.emitted.lock().await.contains(&event_id) {
            debug!(event_id = %event_id, receiver = %part.receiver_account_id, "dropping already-emitted duplicate");
            return;
        }

        let mut pending = self.pending.lock().await;
        if let Some(entry) = pending.get_mut(&event_id) {
            if entry.seen_accounts.insert(part.receiver_account_id.clone()) {
                entry.event.visible_to.push(part.receiver_account_id);
            }
            for mention in part.mentions {
                if !entry.event.mentions.contains(&mention) {
                    entry.event.mentions.push(mention);
                }
            }
            if entry.event.reply_to_event_id.is_none() && part.reply_to_event_id.is_some() {
                entry.event.reply_to_event_id = part.reply_to_event_id;
            }
            if is_fallback_display_name(&entry.event.sender.user_id, &entry.event.sender.display_name)
                && !is_fallback_display_name(&part.sender.user_id, &part.sender.display_name)
            {
                entry.event.sender.display_name = part.sender.display_name;
            }
            // A room observed by >1 managed account (or marked non-direct by any account) is a group chat.
            if !part.is_direct || entry.event.visible_to.len() > 1 {
                entry.event.is_direct = false;
            }
            return;
        }

        let mut seen = HashSet::new();
        seen.insert(part.receiver_account_id.clone());

        let mut deduped_mentions = Vec::with_capacity(part.mentions.len());
        for mention in part.mentions {
            if !deduped_mentions.contains(&mention) {
                deduped_mentions.push(mention);
            }
        }

        let event = RoomMessageEvent {
            event_id: event_id.clone(),
            room_id: part.room_id,
            is_direct: part.is_direct,
            visible_to: vec![part.receiver_account_id],
            sender: part.sender,
            mentions: deduped_mentions,
            reply_to_event_id: part.reply_to_event_id,
            msg_type: part.msg_type,
            body: part.body,
            media_local_path: part.media_local_path,
            timestamp_ms: part.timestamp_ms,
        };

        pending.insert(
            event_id.clone(),
            PendingEvent {
                event,
                seen_accounts: seen,
            },
        );
        drop(pending);

        let pending_ref = Arc::clone(&self.pending);
        let emitted_ref = Arc::clone(&self.emitted);
        let tx = self.outbound_tx.clone();
        let window = self.window;

        tokio::spawn(async move {
            tokio::time::sleep(window).await;
            let maybe_item = pending_ref.lock().await.remove(&event_id);
            if let Some(item) = maybe_item {
                emitted_ref.lock().await.insert(event_id.clone());

                debug!(
                    event_id = %event_id,
                    visible_count = item.event.visible_to.len(),
                    is_direct = item.event.is_direct,
                    "emitting deduplicated room.message"
                );
                let _ = tx.send(InboundEnvelope::RoomMessage(item.event)).await;
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn collapses_multiple_accounts_into_single_event() {
        let (tx, mut rx) = mpsc::channel(8);
        let dedup = DedupAggregator::new(50, tx);

        for acc in ["@luna:d", "@kai:d", "@mira:d", "@luna:d"] {
            dedup
                .ingest(DecryptedMessagePart {
                    receiver_account_id: acc.to_string(),
                    event_id: "$evt_1".to_string(),
                    room_id: "!room:d".to_string(),
                    is_direct: false,
                    sender: SenderInfo {
                        user_id: "@you:d".to_string(),
                        display_name: "阿明".to_string(),
                    },
                    mentions: vec!["@luna:d".to_string()],
                    reply_to_event_id: None,
                    msg_type: "text".to_string(),
                    body: "晚上去吃烧烤吗？".to_string(),
                    media_local_path: None,
                    timestamp_ms: 1764918000000,
                })
                .await;
        }

        let first = rx.recv().await.expect("expected 1 deduplicated event");
        match first {
            InboundEnvelope::RoomMessage(msg) => {
                assert_eq!(msg.event_id, "$evt_1");
                assert_eq!(msg.visible_to, vec!["@luna:d", "@kai:d", "@mira:d"]);
            }
            _ => panic!("unexpected envelope variant"),
        }

        assert!(rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn merges_mentions_reply_display_name_and_forces_group_mode() {
        let (tx, mut rx) = mpsc::channel(8);
        let dedup = DedupAggregator::new(40, tx);

        dedup
            .ingest(DecryptedMessagePart {
                receiver_account_id: "@test-luna:d".to_string(),
                event_id: "$evt_merge".to_string(),
                room_id: "!group:d".to_string(),
                is_direct: true, // stale m.direct flag on first account
                sender: SenderInfo {
                    user_id: "@you:d".to_string(),
                    display_name: "you".to_string(), // fallback localpart
                },
                mentions: vec!["@test-luna:d".to_string()],
                reply_to_event_id: None,
                msg_type: "text".to_string(),
                body: "@Luna @Kai 晚上吃啥？".to_string(),
                media_local_path: None,
                timestamp_ms: 1764918000100,
            })
            .await;

        dedup
            .ingest(DecryptedMessagePart {
                receiver_account_id: "@test-kai:d".to_string(),
                event_id: "$evt_merge".to_string(),
                room_id: "!group:d".to_string(),
                is_direct: true,
                sender: SenderInfo {
                    user_id: "@you:d".to_string(),
                    display_name: "阿明".to_string(),
                },
                mentions: vec!["@test-luna:d".to_string(), "@test-kai:d".to_string()],
                reply_to_event_id: Some("$prev_1".to_string()),
                msg_type: "text".to_string(),
                body: "@Luna @Kai 晚上吃啥？".to_string(),
                media_local_path: None,
                timestamp_ms: 1764918000100,
            })
            .await;

        let msg = match rx.recv().await.expect("expected merged event") {
            InboundEnvelope::RoomMessage(m) => m,
            _ => panic!("unexpected envelope variant"),
        };

        assert!(!msg.is_direct, "multi-account room must never be marked is_direct");
        assert_eq!(msg.visible_to, vec!["@test-luna:d", "@test-kai:d"]);
        assert_eq!(msg.mentions, vec!["@test-luna:d", "@test-kai:d"]);
        assert_eq!(msg.reply_to_event_id.as_deref(), Some("$prev_1"));
        assert_eq!(msg.sender.display_name, "阿明");
    }

    #[tokio::test]
    async fn drops_late_straggler_duplicates_after_window() {
        let (tx, mut rx) = mpsc::channel(8);
        let dedup = DedupAggregator::new(30, tx);

        let mk_part = |acc: &str| DecryptedMessagePart {
            receiver_account_id: acc.to_string(),
            event_id: "$evt_late".to_string(),
            room_id: "!group:d".to_string(),
            is_direct: false,
            sender: SenderInfo {
                user_id: "@you:d".to_string(),
                display_name: "阿明".to_string(),
            },
            mentions: vec![],
            reply_to_event_id: None,
            msg_type: "text".to_string(),
            body: "hello".to_string(),
            media_local_path: None,
            timestamp_ms: 1764918000200,
        };

        dedup.ingest(mk_part("@test-luna:d")).await;
        let _ = rx.recv().await.expect("expected first emission");

        // Late account arrives after window elapsed -> must be dropped
        dedup.ingest(mk_part("@test-kai:d")).await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn emitted_cache_evicts_fifo_without_clearing_recent() {
        let mut cache = EmittedCache::new(3);
        cache.insert("$1".into());
        cache.insert("$2".into());
        cache.insert("$3".into());
        cache.insert("$4".into());

        assert!(!cache.contains("$1"));
        assert!(cache.contains("$2"));
        assert!(cache.contains("$3"));
        assert!(cache.contains("$4"));
    }
}
