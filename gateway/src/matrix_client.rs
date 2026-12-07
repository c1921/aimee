use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;
use tokio::task::JoinHandle;
use tracing::info;
#[cfg(feature = "matrix")]
use tracing::warn;

use crate::dedup::DedupAggregator;
use crate::media::VoicePayload;

/// Persisted Matrix session credentials (never re-login with password on restart).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccountSession {
    pub user_id: String,
    pub device_id: String,
    pub access_token: String,
    pub homeserver_url: String,
    /// Optional password used ONLY for one-time UIAA cross-signing bootstrap (never for login).
    #[serde(default)]
    pub password: Option<String>,
}

/// Loads persisted account credentials from `accounts.json`.
pub async fn load_account_session(
    credentials_path: &Path,
    account_id: &str,
) -> Result<Option<AccountSession>> {
    if !credentials_path.exists() {
        return Ok(None);
    }
    let raw = tokio::fs::read_to_string(credentials_path)
        .await
        .with_context(|| format!("failed to read credentials file {}", credentials_path.display()))?;
    let map: HashMap<String, AccountSession> = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse credentials JSON {}", credentials_path.display()))?;
    Ok(map.get(account_id).cloned())
}

/// E2EE trust configuration tailored for Element X seamless communication.
#[derive(Debug, Clone, Copy)]
pub struct EncryptionPolicy {
    /// TOFU permissive mode: allow sending/decrypting events for unverified devices.
    pub allow_unverified_devices: bool,
    /// Disable interactive cross-signing bootstrap for passwordless restored bots.
    pub auto_cross_signing: bool,
}

impl Default for EncryptionPolicy {
    fn default() -> Self {
        Self {
            allow_unverified_devices: true,
            auto_cross_signing: false,
        }
    }
}

/// Thin gateway wrapper around a single character's `matrix-sdk` Client.
///
/// Built with `--features matrix` for full E2EE (`vodozemac`) + SQLite store;
/// without the feature it compiles as an in-process stub for local IPC/engine testing.
pub struct MatrixClientHandle {
    pub account_id: String,
    pub homeserver_url: String,
    pub store_dir: PathBuf,
    pub encryption_policy: EncryptionPolicy,
    syncing: AtomicBool,
    sync_task: Mutex<Option<JoinHandle<()>>>,
    #[cfg(feature = "matrix")]
    client: matrix_sdk::Client,
}

impl std::fmt::Debug for MatrixClientHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MatrixClientHandle")
            .field("account_id", &self.account_id)
            .field("homeserver_url", &self.homeserver_url)
            .field("store_dir", &self.store_dir)
            .field("syncing", &self.syncing.load(Ordering::SeqCst))
            .finish()
    }
}

impl MatrixClientHandle {
    pub async fn restore_or_init(
        account_id: String,
        homeserver_url: String,
        store_dir: PathBuf,
        session: Option<AccountSession>,
    ) -> Result<Self> {
        tokio::fs::create_dir_all(&store_dir).await?;
        let policy = EncryptionPolicy::default();

        #[cfg(feature = "matrix")]
        {
            use matrix_sdk::authentication::matrix::MatrixSession;
            use matrix_sdk::encryption::{BackupDownloadStrategy, EncryptionSettings};
            use matrix_sdk::ruma::events::room::member::{
                MembershipState, StrippedRoomMemberEvent,
            };
            use matrix_sdk::ruma::{OwnedDeviceId, UserId};
            use matrix_sdk::{Client, Room, SessionMeta, SessionTokens};

            let sess = session.ok_or_else(|| {
                anyhow::anyhow!(
                    "missing persisted AccountSession for {account_id}; password re-login is forbidden"
                )
            })?;

            let hs_url = if sess.homeserver_url.is_empty() {
                homeserver_url.clone()
            } else {
                sess.homeserver_url.clone()
            };

            // ClientBuilder defaults to TOFU permissive mode:
            // `TrustRequirement::Untrusted` + `CollectStrategy::AllDevices`.
            let client = Client::builder()
                .homeserver_url(&hs_url)
                .sqlite_store(&store_dir, None)
                .with_encryption_settings(EncryptionSettings {
                    auto_enable_cross_signing: policy.auto_cross_signing,
                    auto_enable_backups: false,
                    backup_download_strategy: BackupDownloadStrategy::OneShot,
                })
                .build()
                .await
                .with_context(|| format!("failed to build matrix-sdk Client for {account_id}"))?;

            let user_id = UserId::parse(&sess.user_id)
                .with_context(|| format!("invalid user_id {}", sess.user_id))?;
            let device_id = OwnedDeviceId::from(sess.device_id.as_str());

            let matrix_session = MatrixSession {
                meta: SessionMeta { user_id, device_id },
                tokens: SessionTokens {
                    access_token: sess.access_token.clone(),
                    refresh_token: None,
                },
            };

            client
                .matrix_auth()
                .restore_session(matrix_session, matrix_sdk::store::RoomLoadSettings::default())
                .await
                .with_context(|| format!("failed to restore MatrixSession for {account_id}"))?;

            // One-time cross-signing self-verification bootstrap so Element X does not show
            // red "encrypted by an unverified device" warnings. Never re-logs in.
            ensure_cross_signing_bootstrapped(&client, &account_id, sess.password.as_deref()).await;

            // Auto-accept room invitations (TOFU seamless DM/group join)
            let invite_account_id = account_id.clone();
            client.add_event_handler(
                move |room_member: StrippedRoomMemberEvent, client: Client, room: Room| {
                    let invite_account_id = invite_account_id.clone();
                    async move {
                        let Some(own_id) = client.user_id() else {
                            return;
                        };
                        if room_member.state_key != own_id
                            || room_member.content.membership != MembershipState::Invite
                        {
                            return;
                        }

                        let room_id = room.room_id().to_owned();
                        info!(
                            account_id = %invite_account_id,
                            room_id = %room_id,
                            inviter = %room_member.sender,
                            "received room invite, auto-joining"
                        );

                        tokio::spawn(async move {
                            let mut delay_secs = 1u64;
                            for attempt in 1..=5 {
                                match room.join().await {
                                    Ok(_) => {
                                        info!(
                                            account_id = %invite_account_id,
                                            room_id = %room_id,
                                            attempt,
                                            "auto-joined invited room"
                                        );
                                        return;
                                    }
                                    Err(err) => {
                                        warn!(
                                            account_id = %invite_account_id,
                                            room_id = %room_id,
                                            attempt,
                                            error = %err,
                                            "auto-join attempt failed, retrying"
                                        );
                                        tokio::time::sleep(std::time::Duration::from_secs(delay_secs)).await;
                                        delay_secs = (delay_secs * 2).min(16);
                                    }
                                }
                            }
                        });
                    }
                },
            );

            info!(
                account_id = %account_id,
                device_id = %sess.device_id,
                homeserver_url = %hs_url,
                store_dir = %store_dir.display(),
                allow_unverified_devices = policy.allow_unverified_devices,
                "restored MatrixClientHandle with SQLite Crypto Store"
            );

            Ok(Self {
                account_id,
                homeserver_url: hs_url,
                store_dir,
                encryption_policy: policy,
                syncing: AtomicBool::new(false),
                sync_task: Mutex::new(None),
                client,
            })
        }

        #[cfg(not(feature = "matrix"))]
        {
            info!(
                account_id = %account_id,
                store_dir = %store_dir.display(),
                has_session = session.is_some(),
                allow_unverified_devices = policy.allow_unverified_devices,
                "initialized MatrixClientHandle (stub mode)"
            );

            Ok(Self {
                account_id,
                homeserver_url,
                store_dir,
                encryption_policy: policy,
                syncing: AtomicBool::new(false),
                sync_task: Mutex::new(None),
            })
        }
    }

    pub async fn start_sync(&self, dedup: Arc<DedupAggregator>) -> Result<()> {
        if self.syncing.swap(true, Ordering::SeqCst) {
            return Ok(());
        }

        #[cfg(feature = "matrix")]
        {
            use matrix_sdk::config::SyncSettings;
            use matrix_sdk::ruma::events::room::message::{
                MessageType, OriginalSyncRoomMessageEvent, Relation,
            };
            use matrix_sdk::{Client, Room, RoomState};

            use crate::dedup::DecryptedMessagePart;
            use crate::ipc::SenderInfo;

            // Initial sync_once with timeout=0 absorbs pre-startup history immediately (<100ms)
            // instead of long-polling 30s, keeping cold-start/restart latency sub-second.
            let initial_response = self
                .client
                .sync_once(SyncSettings::default().timeout(std::time::Duration::from_secs(0)))
                .await
                .with_context(|| format!("initial sync_once failed for {}", self.account_id))?;

            // Join any pending invited rooms discovered during initial sync.
            for invited_room in self.client.invited_rooms() {
                let room_id = invited_room.room_id().to_owned();
                let acc = self.account_id.clone();
                tokio::spawn(async move {
                    if let Err(err) = invited_room.join().await {
                        warn!(account_id = %acc, room_id = %room_id, error = %err, "failed to join pending invite");
                    } else {
                        info!(account_id = %acc, room_id = %room_id, "joined pending invited room on startup");
                    }
                });
            }

            let receiver_account_id = self.account_id.clone();
            let dedup_ref = Arc::clone(&dedup);

            self.client.add_event_handler(
                move |ev: OriginalSyncRoomMessageEvent, room: Room, client: Client| {
                    let receiver_account_id = receiver_account_id.clone();
                    let dedup_ref = Arc::clone(&dedup_ref);
                    async move {
                        if room.state() != RoomState::Joined {
                            return;
                        }
                        if client.user_id().is_some_and(|own| own == ev.sender) {
                            return;
                        }

                        let (msg_type, body, formatted_body) = match &ev.content.msgtype {
                            MessageType::Text(t) => (
                                "text".to_string(),
                                t.body.clone(),
                                t.formatted.as_ref().map(|f| f.body.as_str()),
                            ),
                            MessageType::Notice(n) => (
                                "notice".to_string(),
                                n.body.clone(),
                                n.formatted.as_ref().map(|f| f.body.as_str()),
                            ),
                            MessageType::Emote(e) => (
                                "emote".to_string(),
                                e.body.clone(),
                                e.formatted.as_ref().map(|f| f.body.as_str()),
                            ),
                            MessageType::Image(i) => ("image".to_string(), i.body.clone(), None),
                            MessageType::Audio(a) => ("audio".to_string(), a.body.clone(), None),
                            MessageType::Video(v) => ("video".to_string(), v.body.clone(), None),
                            MessageType::File(f) => ("file".to_string(), f.body.clone(), None),
                            _ => ("other".to_string(), ev.content.body().to_string(), None),
                        };

                        let reply_to_event_id = match &ev.content.relates_to {
                            Some(Relation::Reply(reply)) => {
                                Some(reply.in_reply_to.event_id.to_string())
                            }
                            Some(Relation::Thread(thread)) => {
                                thread.in_reply_to.as_ref().map(|r| r.event_id.to_string())
                            }
                            _ => None,
                        };

                        let mut mentions: Vec<String> = ev
                            .content
                            .mentions
                            .as_ref()
                            .map(|m| m.user_ids.iter().map(|u| u.to_string()).collect())
                            .unwrap_or_default();
                        if let Some(html) = formatted_body {
                            for parsed_mxid in extract_matrix_to_mentions(html) {
                                if !mentions.contains(&parsed_mxid) {
                                    mentions.push(parsed_mxid);
                                }
                            }
                        }

                        // A room with >2 active members is always a group chat even if stale `m.direct` is set.
                        let is_direct = room.is_direct().await.unwrap_or(false)
                            && room.active_members_count() <= 2;
                        let display_name = match room.get_member_no_sync(&ev.sender).await {
                            Ok(Some(member)) => member
                                .display_name()
                                .map(|s| s.to_string())
                                .unwrap_or_else(|| ev.sender.localpart().to_string()),
                            _ => ev.sender.localpart().to_string(),
                        };

                        let timestamp_ms: u64 = ev.origin_server_ts.0.into();

                        dedup_ref
                            .ingest(DecryptedMessagePart {
                                receiver_account_id,
                                event_id: ev.event_id.to_string(),
                                room_id: room.room_id().to_string(),
                                is_direct,
                                sender: SenderInfo {
                                    user_id: ev.sender.to_string(),
                                    display_name,
                                },
                                mentions,
                                reply_to_event_id,
                                msg_type,
                                body,
                                media_local_path: None,
                                timestamp_ms,
                            })
                            .await;
                    }
                },
            );

            let client_clone = self.client.clone();
            let acc_id = self.account_id.clone();
            let mut next_token = Some(initial_response.next_batch);

            let handle = tokio::spawn(async move {
                loop {
                    let mut settings = SyncSettings::default();
                    if let Some(tok) = next_token.take() {
                        settings = settings.token(tok);
                    }
                    info!(account_id = %acc_id, "starting matrix-sdk sync loop");
                    match client_clone.sync(settings).await {
                        Ok(_) => {
                            info!(account_id = %acc_id, "matrix-sdk sync loop exited cleanly");
                            break;
                        }
                        Err(err) => {
                            warn!(account_id = %acc_id, error = %err, "matrix-sdk sync error; retrying in 3s");
                            tokio::time::sleep(std::time::Duration::from_secs(3)).await;
                        }
                    }
                }
            });

            *self.sync_task.lock().await = Some(handle);
        }

        #[cfg(not(feature = "matrix"))]
        {
            let _ = dedup;
        }

        Ok(())
    }

    pub async fn stop_sync(&self) {
        self.syncing.store(false, Ordering::SeqCst);
        if let Some(handle) = self.sync_task.lock().await.take() {
            handle.abort();
        }
    }

    pub fn is_syncing(&self) -> bool {
        self.syncing.load(Ordering::SeqCst)
    }

    pub async fn join_room(&self, room_id: &str) -> Result<()> {
        #[cfg(feature = "matrix")]
        {
            use matrix_sdk::ruma::RoomId;
            let parsed = RoomId::parse(room_id)
                .with_context(|| format!("invalid room_id {room_id}"))?;
            self.client.join_room_by_id(&parsed).await?;
        }
        info!(account_id = %self.account_id, room_id = %room_id, "matrix join_room");
        Ok(())
    }

    pub async fn send_read_receipt(&self, room_id: &str, event_id: &str) -> Result<()> {
        #[cfg(feature = "matrix")]
        {
            use matrix_sdk::ruma::api::client::receipt::create_receipt::v3::ReceiptType;
            use matrix_sdk::ruma::events::receipt::ReceiptThread;
            use matrix_sdk::ruma::{EventId, RoomId};

            let parsed_room = RoomId::parse(room_id)
                .with_context(|| format!("invalid room_id {room_id}"))?;
            let parsed_event = EventId::parse(event_id)
                .with_context(|| format!("invalid event_id {event_id}"))?;
            let room = self
                .client
                .get_room(&parsed_room)
                .ok_or_else(|| anyhow::anyhow!("room {room_id} not found for {}", self.account_id))?;

            room.send_single_receipt(
                ReceiptType::Read,
                ReceiptThread::Unthreaded,
                parsed_event,
            )
            .await?;
        }
        info!(account_id = %self.account_id, room_id = %room_id, event_id = %event_id, "matrix m.read");
        Ok(())
    }

    pub async fn set_typing(
        &self,
        room_id: &str,
        typing: bool,
        timeout_ms: Option<u64>,
    ) -> Result<()> {
        #[cfg(feature = "matrix")]
        {
            use matrix_sdk::ruma::RoomId;

            let parsed_room = RoomId::parse(room_id)
                .with_context(|| format!("invalid room_id {room_id}"))?;
            let room = self
                .client
                .get_room(&parsed_room)
                .ok_or_else(|| anyhow::anyhow!("room {room_id} not found for {}", self.account_id))?;

            room.typing_notice(typing).await?;
        }
        info!(account_id = %self.account_id, room_id = %room_id, typing, ?timeout_ms, "matrix typing");
        Ok(())
    }

    pub async fn send_text(
        &self,
        room_id: &str,
        text: &str,
        reply_to: Option<&str>,
    ) -> Result<String> {
        #[cfg(feature = "matrix")]
        {
            use matrix_sdk::ruma::events::relation::{InReplyTo, Reply};
            use matrix_sdk::ruma::events::room::message::{Relation, RoomMessageEventContent};
            use matrix_sdk::ruma::{EventId, RoomId};

            let parsed_room = RoomId::parse(room_id)
                .with_context(|| format!("invalid room_id {room_id}"))?;
            let room = self
                .client
                .get_room(&parsed_room)
                .ok_or_else(|| anyhow::anyhow!("room {room_id} not found for {}", self.account_id))?;

            let mut content = RoomMessageEventContent::text_plain(text);
            if let Some(reply_id) = reply_to {
                match EventId::parse(reply_id) {
                    Ok(parsed_reply) => {
                        content.relates_to =
                            Some(Relation::Reply(Reply::new(InReplyTo::new(parsed_reply))));
                    }
                    Err(err) => {
                        warn!(
                            account_id = %self.account_id,
                            room_id = %room_id,
                            reply_to = %reply_id,
                            error = %err,
                            "ignoring malformed reply_to event_id"
                        );
                    }
                }
            }

            let resp = room.send(content).await?;
            let sent_event_id = resp.response.event_id.to_string();
            info!(
                account_id = %self.account_id,
                room_id = %room_id,
                event_id = %sent_event_id,
                ?reply_to,
                text_len = text.len(),
                "matrix send_text"
            );
            return Ok(sent_event_id);
        }

        #[cfg(not(feature = "matrix"))]
        {
            let generated_event_id = format!("$local_{}", uuid::Uuid::new_v4().simple());
            info!(
                account_id = %self.account_id,
                room_id = %room_id,
                event_id = %generated_event_id,
                ?reply_to,
                text_len = text.len(),
                "matrix send_text (stub)"
            );
            Ok(generated_event_id)
        }
    }

    pub async fn send_reaction(
        &self,
        room_id: &str,
        event_id: &str,
        emoji: &str,
    ) -> Result<String> {
        let trimmed_emoji = emoji.trim();
        if trimmed_emoji.is_empty() {
            anyhow::bail!("reaction emoji cannot be empty");
        }

        #[cfg(feature = "matrix")]
        {
            use matrix_sdk::ruma::events::reaction::ReactionEventContent;
            use matrix_sdk::ruma::events::relation::Annotation;
            use matrix_sdk::ruma::{EventId, RoomId};

            let parsed_room = RoomId::parse(room_id)
                .with_context(|| format!("invalid room_id {room_id}"))?;
            let parsed_event = EventId::parse(event_id)
                .with_context(|| format!("invalid event_id {event_id}"))?;
            let room = self
                .client
                .get_room(&parsed_room)
                .ok_or_else(|| anyhow::anyhow!("room {room_id} not found for {}", self.account_id))?;

            let content = ReactionEventContent::new(Annotation::new(
                parsed_event,
                trimmed_emoji.to_string(),
            ));
            let resp = room.send(content).await?;
            let sent_event_id = resp.response.event_id.to_string();
            info!(
                account_id = %self.account_id,
                room_id = %room_id,
                target_event_id = %event_id,
                emoji = %trimmed_emoji,
                event_id = %sent_event_id,
                "matrix send_reaction"
            );
            return Ok(sent_event_id);
        }

        #[cfg(not(feature = "matrix"))]
        {
            let generated_event_id = format!("$react_{}", uuid::Uuid::new_v4().simple());
            info!(
                account_id = %self.account_id,
                room_id = %room_id,
                target_event_id = %event_id,
                emoji = %trimmed_emoji,
                event_id = %generated_event_id,
                "matrix send_reaction (stub)"
            );
            Ok(generated_event_id)
        }
    }

    pub async fn send_voice(&self, room_id: &str, payload: &VoicePayload) -> Result<String> {
        let generated_event_id = format!("$voice_{}", uuid::Uuid::new_v4().simple());
        info!(
            account_id = %self.account_id,
            room_id = %room_id,
            event_id = %generated_event_id,
            duration_ms = payload.duration_ms,
            waveform_len = payload.waveform.len(),
            "matrix send_voice (MSC3245/MSC1767)"
        );
        Ok(generated_event_id)
    }

    pub async fn send_image(&self, room_id: &str, file_path: &str, mime: &str) -> Result<String> {
        let generated_event_id = format!("$img_{}", uuid::Uuid::new_v4().simple());
        info!(
            account_id = %self.account_id,
            room_id = %room_id,
            event_id = %generated_event_id,
            file_path = %file_path,
            mime = %mime,
            "matrix send_image"
        );
        Ok(generated_event_id)
    }

    pub async fn redact(&self, room_id: &str, event_id: &str) -> Result<()> {
        #[cfg(feature = "matrix")]
        {
            use matrix_sdk::ruma::{EventId, RoomId};

            let parsed_room = RoomId::parse(room_id)
                .with_context(|| format!("invalid room_id {room_id}"))?;
            let parsed_event = EventId::parse(event_id)
                .with_context(|| format!("invalid event_id {event_id}"))?;
            let room = self
                .client
                .get_room(&parsed_room)
                .ok_or_else(|| anyhow::anyhow!("room {room_id} not found for {}", self.account_id))?;

            room.redact(&parsed_event, None, None).await?;
        }
        info!(account_id = %self.account_id, room_id = %room_id, event_id = %event_id, "matrix redact");
        Ok(())
    }

    pub async fn set_presence(&self, status: &str) -> Result<()> {
        let normalized = status.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "online" | "unavailable" | "offline" => {}
            _ => anyhow::bail!("invalid presence status: {status}"),
        }

        #[cfg(feature = "matrix")]
        {
            use matrix_sdk::ruma::api::client::presence::set_presence::v3::Request as SetPresenceRequest;
            use matrix_sdk::ruma::presence::PresenceState;
            use matrix_sdk::ruma::UserId;

            let presence = match normalized.as_str() {
                "online" => PresenceState::Online,
                "unavailable" => PresenceState::Unavailable,
                "offline" => PresenceState::Offline,
                _ => unreachable!(),
            };
            let user_id = match self.client.user_id() {
                Some(uid) => uid.to_owned(),
                None => UserId::parse(&self.account_id)
                    .with_context(|| format!("invalid user_id {}", self.account_id))?,
            };
            let request = SetPresenceRequest::new(user_id, presence);
            if let Err(err) = self.client.send(request).await {
                let err_text = err.to_string();
                let unsupported = err_text.contains("M_UNRECOGNIZED")
                    || err_text.contains("404")
                    || err_text.contains("405")
                    || err_text.contains("501")
                    || err_text.to_ascii_lowercase().contains("presence");
                if unsupported {
                    warn!(
                        account_id = %self.account_id,
                        status = %normalized,
                        error = %err,
                        "homeserver rejected presence update; continuing gracefully"
                    );
                } else {
                    return Err(err.into());
                }
            }
        }

        info!(account_id = %self.account_id, status = %normalized, "matrix presence");
        Ok(())
    }
}

/// Extracts `@user:domain` MXIDs from `https://matrix.to/#/...` mention links in HTML formatted_body.
pub fn extract_matrix_to_mentions(formatted_body: &str) -> Vec<String> {
    let mut results = Vec::new();
    let needle = "matrix.to/#/";
    let mut rest = formatted_body;
    while let Some(idx) = rest.find(needle) {
        let after = &rest[idx + needle.len()..];
        let end = after
            .find(|c: char| {
                c.is_whitespace() || matches!(c, '"' | '\'' | '<' | '>' | ')' | '?' | '#')
            })
            .unwrap_or(after.len());
        let raw_token = &after[..end];
        let decoded = raw_token.replace("%40", "@").replace("%3A", ":").replace("%3a", ":");
        if decoded.starts_with('@') {
            if let Some((local, server)) = decoded.split_once(':') {
                if local.len() > 1 && !server.is_empty() && !results.contains(&decoded) {
                    results.push(decoded);
                }
            }
        }
        rest = &after[end..];
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_plain_and_encoded_matrix_to_mentions() {
        let html = r#"<a href="https://matrix.to/#/@test-luna:matrix.example.com">Luna</a> 和 <a href="https://matrix.to/#/%40test-kai%3Amatrix.example.com">Kai</a> 再来一次 <a href="https://matrix.to/#/@test-luna:matrix.example.com">Luna</a>"#;
        assert_eq!(
            extract_matrix_to_mentions(html),
            vec![
                "@test-luna:matrix.example.com".to_string(),
                "@test-kai:matrix.example.com".to_string(),
            ]
        );
    }

    #[tokio::test]
    async fn send_reaction_rejects_empty_emoji() {
        let dir = std::env::temp_dir().join("aimee_matrix_client_test");
        let handle = MatrixClientHandle::restore_or_init(
            "@test-luna:matrix.example.com".into(),
            "https://matrix.example.com".into(),
            dir,
            None,
        )
        .await
        .expect("stub handle init");

        let err = handle
            .send_reaction("!room:matrix.example.com", "$evt1", "   ")
            .await;
        assert!(err.is_err());

        let ok_id = handle
            .send_reaction("!room:matrix.example.com", "$evt1", "😂")
            .await
            .expect("valid reaction should succeed");
        assert!(ok_id.starts_with("$react_"));
    }
}

#[cfg(feature = "matrix")]
async fn ensure_cross_signing_bootstrapped(
    client: &matrix_sdk::Client,
    account_id: &str,
    password: Option<&str>,
) {
    use matrix_sdk::ruma::api::client::uiaa::{
        AuthData, MatrixUserIdentifier, Password, UserIdentifier,
    };

    let enc = client.encryption();
    if let Some(status) = enc.cross_signing_status().await {
        if status.is_complete() {
            return;
        }
    }

    match enc.bootstrap_cross_signing_if_needed(None).await {
        Ok(()) => {
            info!(account_id = %account_id, "cross-signing bootstrapped (no UIAA required)");
        }
        Err(err) => {
            let Some(uiaa_info) = err.as_uiaa_response() else {
                warn!(account_id = %account_id, error = %err, "cross-signing bootstrap skipped");
                return;
            };
            let Some(pwd) = password.filter(|p| !p.is_empty()) else {
                warn!(account_id = %account_id, "cross-signing requires UIAA password but none in accounts.json");
                return;
            };

            let mut auth_pwd = Password::new(
                UserIdentifier::Matrix(MatrixUserIdentifier::new(account_id.to_string())),
                pwd.to_string(),
            );
            auth_pwd.session = uiaa_info.session.clone();

            match enc
                .bootstrap_cross_signing_if_needed(Some(AuthData::Password(auth_pwd)))
                .await
            {
                Ok(()) => {
                    info!(account_id = %account_id, "cross-signing bootstrapped via UIAA password");
                }
                Err(uiaa_err) => {
                    warn!(account_id = %account_id, error = %uiaa_err, "cross-signing UIAA bootstrap failed");
                }
            }
        }
    }
}
