use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{mpsc, Mutex};
use tracing::debug;

use crate::ipc::{InboundEnvelope, RoomMessageEvent, SenderInfo};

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

/// 150ms sliding-window deduplicator across hot-pool Matrix accounts.
///
/// When N accounts decrypt the same `event_id` within `window_ms`, they are
/// collapsed into a single `room.message` IPC event containing `visible_to`.
pub struct DedupAggregator {
    window: Duration,
    outbound_tx: mpsc::Sender<InboundEnvelope>,
    pending: Arc<Mutex<HashMap<String, PendingEvent>>>,
    /// Recently emitted event_ids to drop late straggler duplicates.
    emitted: Arc<Mutex<HashSet<String>>>,
}

impl DedupAggregator {
    pub fn new(window_ms: u64, outbound_tx: mpsc::Sender<InboundEnvelope>) -> Self {
        Self {
            window: Duration::from_millis(window_ms),
            outbound_tx,
            pending: Arc::new(Mutex::new(HashMap::new())),
            emitted: Arc::new(Mutex::new(HashSet::new())),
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
            return;
        }

        let mut seen = HashSet::new();
        seen.insert(part.receiver_account_id.clone());

        let event = RoomMessageEvent {
            event_id: event_id.clone(),
            room_id: part.room_id,
            is_direct: part.is_direct,
            visible_to: vec![part.receiver_account_id],
            sender: part.sender,
            mentions: part.mentions,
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
                let mut emitted = emitted_ref.lock().await;
                if emitted.len() > 10_000 {
                    emitted.clear();
                }
                emitted.insert(event_id.clone());
                drop(emitted);

                debug!(
                    event_id = %event_id,
                    visible_count = item.event.visible_to.len(),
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
}
