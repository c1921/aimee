use std::sync::Arc;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use axum::Json;
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, watch, Mutex};
use tracing::{error, info, warn};

use crate::dedup::DedupAggregator;
use crate::media::MediaBridge;
use crate::pool::PoolManager;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SenderInfo {
    pub user_id: String,
    pub display_name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoomMessageEvent {
    pub event_id: String,
    pub room_id: String,
    pub is_direct: bool,
    pub visible_to: Vec<String>,
    pub sender: SenderInfo,
    pub mentions: Vec<String>,
    pub reply_to_event_id: Option<String>,
    pub msg_type: String,
    pub body: String,
    pub media_local_path: Option<String>,
    pub timestamp_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CmdAckEvent {
    pub cmd_id: String,
    pub action: String,
    pub ok: bool,
    pub event_id: Option<String>,
    pub error: Option<String>,
}

/// Rust -> Python standardized inbound IPC envelopes.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum InboundEnvelope {
    #[serde(rename = "room.message")]
    RoomMessage(RoomMessageEvent),
    #[serde(rename = "cmd.ack")]
    CmdAck(CmdAckEvent),
}

/// Python -> Rust outbound action commands.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "action")]
pub enum OutboundAction {
    #[serde(rename = "pool.wake")]
    PoolWake {
        cmd_id: String,
        account_id: String,
    },
    #[serde(rename = "pool.sleep")]
    PoolSleep {
        cmd_id: String,
        account_id: String,
    },
    #[serde(rename = "room.join")]
    RoomJoin {
        cmd_id: String,
        account_id: String,
        room_id: String,
    },
    #[serde(rename = "room.read")]
    RoomRead {
        cmd_id: String,
        account_id: String,
        room_id: String,
        event_id: String,
    },
    #[serde(rename = "room.typing")]
    RoomTyping {
        cmd_id: String,
        account_id: String,
        room_id: String,
        typing: bool,
        timeout_ms: Option<u64>,
    },
    #[serde(rename = "room.send_text")]
    RoomSendText {
        cmd_id: String,
        account_id: String,
        room_id: String,
        text: String,
        reply_to: Option<String>,
    },
    #[serde(rename = "room.send_reaction")]
    RoomSendReaction {
        cmd_id: String,
        account_id: String,
        room_id: String,
        event_id: String,
        emoji: String,
    },
    #[serde(rename = "room.send_voice")]
    RoomSendVoice {
        cmd_id: String,
        account_id: String,
        room_id: String,
        ogg_path: String,
        duration_ms: u64,
        waveform: Vec<u16>,
    },
    #[serde(rename = "room.send_image")]
    RoomSendImage {
        cmd_id: String,
        account_id: String,
        room_id: String,
        file_path: String,
        mime: String,
    },
    #[serde(rename = "room.redact")]
    RoomRedact {
        cmd_id: String,
        account_id: String,
        room_id: String,
        event_id: String,
    },
    #[serde(rename = "account.presence")]
    AccountPresence {
        cmd_id: String,
        account_id: String,
        status: String,
    },
}

impl OutboundAction {
    pub fn meta(&self) -> (&str, &str) {
        match self {
            Self::PoolWake { cmd_id, .. } => (cmd_id, "pool.wake"),
            Self::PoolSleep { cmd_id, .. } => (cmd_id, "pool.sleep"),
            Self::RoomJoin { cmd_id, .. } => (cmd_id, "room.join"),
            Self::RoomRead { cmd_id, .. } => (cmd_id, "room.read"),
            Self::RoomTyping { cmd_id, .. } => (cmd_id, "room.typing"),
            Self::RoomSendText { cmd_id, .. } => (cmd_id, "room.send_text"),
            Self::RoomSendReaction { cmd_id, .. } => (cmd_id, "room.send_reaction"),
            Self::RoomSendVoice { cmd_id, .. } => (cmd_id, "room.send_voice"),
            Self::RoomSendImage { cmd_id, .. } => (cmd_id, "room.send_image"),
            Self::RoomRedact { cmd_id, .. } => (cmd_id, "room.redact"),
            Self::AccountPresence { cmd_id, .. } => (cmd_id, "account.presence"),
        }
    }
}

pub struct GatewayState {
    pub ipc_token: String,
    pub pool: Arc<PoolManager>,
    pub dedup: Arc<DedupAggregator>,
    pub media: Arc<MediaBridge>,
    pub inbound_tx: mpsc::Sender<InboundEnvelope>,
    pub inbound_rx: Mutex<Option<mpsc::Receiver<InboundEnvelope>>>,
    /// Signals any previous WS connection to exit and release `inbound_rx` on reconnect.
    pub active_conn_cancel: Mutex<Option<watch::Sender<bool>>>,
}

impl GatewayState {
    pub fn new(
        ipc_token: String,
        pool: Arc<PoolManager>,
        dedup: Arc<DedupAggregator>,
        media: Arc<MediaBridge>,
        inbound_tx: mpsc::Sender<InboundEnvelope>,
        inbound_rx: mpsc::Receiver<InboundEnvelope>,
    ) -> Self {
        Self {
            ipc_token,
            pool,
            dedup,
            media,
            inbound_tx,
            inbound_rx: Mutex::new(Some(inbound_rx)),
            active_conn_cancel: Mutex::new(None),
        }
    }
}

pub async fn health_handler(State(state): State<Arc<GatewayState>>) -> impl IntoResponse {
    let mut hot = state.pool.hot_account_ids().await;
    hot.sort();
    Json(serde_json::json!({
        "status": "ok",
        "hot_accounts": hot.len(),
        "hot_account_ids": hot,
    }))
}

pub async fn ws_handler(
    ws: WebSocketUpgrade,
    headers: HeaderMap,
    State(state): State<Arc<GatewayState>>,
) -> impl IntoResponse {
    let expected = format!("Bearer {}", state.ipc_token);
    let provided = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default();

    if provided != expected {
        warn!("rejected unauthorized WS IPC connection");
        return StatusCode::UNAUTHORIZED.into_response();
    }

    ws.on_upgrade(move |socket| handle_ws_socket(socket, state))
}

async fn handle_ws_socket(socket: WebSocket, state: Arc<GatewayState>) {
    info!("python engine connected over IPC WebSocket");

    // Cancel any stale/half-open previous connection so it promptly returns `inbound_rx`.
    let (cancel_tx, mut cancel_rx_send) = watch::channel(false);
    let mut cancel_rx_recv = cancel_tx.subscribe();
    {
        let mut guard = state.active_conn_cancel.lock().await;
        if let Some(prev) = guard.replace(cancel_tx) {
            let _ = prev.send(true);
            warn!("signaled previous IPC WebSocket connection to close");
        }
    }

    let (mut ws_sender, mut ws_receiver) = socket.split();
    let (direct_tx, mut direct_rx) = mpsc::channel::<InboundEnvelope>(256);

    // Acquire the gateway inbound receiver, waiting briefly if the previous connection is shutting down.
    let mut global_rx = None;
    for _ in 0..20 {
        if let Some(rx) = state.inbound_rx.lock().await.take() {
            global_rx = Some(rx);
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }

    let send_task = tokio::spawn(async move {
        loop {
            let envelope = tokio::select! {
                _ = cancel_rx_send.changed() => {
                    if *cancel_rx_send.borrow() {
                        break;
                    }
                    continue;
                }
                Some(msg) = direct_rx.recv() => msg,
                Some(msg) = async {
                    match global_rx.as_mut() {
                        Some(rx) => rx.recv().await,
                        None => std::future::pending().await,
                    }
                } => msg,
                else => break,
            };

            match serde_json::to_string(&envelope) {
                Ok(text) => {
                    if ws_sender.send(Message::Text(text.into())).await.is_err() {
                        break;
                    }
                }
                Err(err) => error!(error = %err, "failed to serialize inbound envelope"),
            }
        }
        global_rx
    });

    loop {
        tokio::select! {
            _ = cancel_rx_recv.changed() => {
                if *cancel_rx_recv.borrow() {
                    break;
                }
            }
            next_msg = ws_receiver.next() => {
                match next_msg {
                    Some(Ok(Message::Text(text))) => match serde_json::from_str::<OutboundAction>(&text) {
                        Ok(cmd) => {
                            let ack = dispatch_command(&state, cmd).await;
                            let _ = direct_tx.send(InboundEnvelope::CmdAck(ack)).await;
                        }
                        Err(err) => {
                            warn!(error = %err, "invalid outbound command JSON from engine");
                        }
                    },
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Err(err)) => {
                        warn!(error = %err, "IPC WebSocket receive error");
                        break;
                    }
                    _ => {}
                }
            }
        }
    }

    drop(direct_tx);
    if let Ok(Some(rx)) = send_task.await {
        *state.inbound_rx.lock().await = Some(rx);
    }
    info!("python engine disconnected from IPC WebSocket");
}

async fn dispatch_command(state: &GatewayState, cmd: OutboundAction) -> CmdAckEvent {
    let (cmd_id, action) = cmd.meta();
    let cmd_id = cmd_id.to_string();
    let action = action.to_string();

    let result: anyhow::Result<Option<String>> = match cmd {
        OutboundAction::PoolWake { account_id, .. } => {
            state.pool.wake(&account_id, None).await.map(|_| None)
        }
        OutboundAction::PoolSleep { account_id, .. } => {
            state.pool.sleep(&account_id).await.map(|_| None)
        }
        OutboundAction::RoomJoin { account_id, room_id, .. } => {
            with_hot_client(state, &account_id, |c| async move { c.join_room(&room_id).await.map(|_| None) }).await
        }
        OutboundAction::RoomRead { account_id, room_id, event_id, .. } => {
            with_hot_client(state, &account_id, |c| async move { c.send_read_receipt(&room_id, &event_id).await.map(|_| None) }).await
        }
        OutboundAction::RoomTyping { account_id, room_id, typing, timeout_ms, .. } => {
            with_hot_client(state, &account_id, |c| async move { c.set_typing(&room_id, typing, timeout_ms).await.map(|_| None) }).await
        }
        OutboundAction::RoomSendText { account_id, room_id, text, reply_to, .. } => {
            with_hot_client(state, &account_id, |c| async move {
                c.send_text(&room_id, &text, reply_to.as_deref()).await.map(Some)
            }).await
        }
        OutboundAction::RoomSendReaction { account_id, room_id, event_id, emoji, .. } => {
            with_hot_client(state, &account_id, |c| async move {
                c.send_reaction(&room_id, &event_id, &emoji).await.map(Some)
            }).await
        }
        OutboundAction::RoomSendVoice { account_id, room_id, ogg_path, duration_ms, waveform, .. } => {
            match state.media.prepare_voice_payload(&ogg_path, duration_ms, waveform) {
                Ok(payload) => with_hot_client(state, &account_id, |c| async move {
                    c.send_voice(&room_id, &payload).await.map(Some)
                }).await,
                Err(e) => Err(e),
            }
        }
        OutboundAction::RoomSendImage { account_id, room_id, file_path, mime, .. } => {
            with_hot_client(state, &account_id, |c| async move {
                c.send_image(&room_id, &file_path, &mime).await.map(Some)
            }).await
        }
        OutboundAction::RoomRedact { account_id, room_id, event_id, .. } => {
            with_hot_client(state, &account_id, |c| async move {
                c.redact(&room_id, &event_id).await.map(|_| None)
            }).await
        }
        OutboundAction::AccountPresence { account_id, status, .. } => {
            if status.trim().eq_ignore_ascii_case("offline")
                && state.pool.get_hot_client(&account_id).await.is_none()
            {
                info!(
                    %account_id,
                    "skipping offline presence sync for already-cold account"
                );
                Ok(None)
            } else {
                with_hot_client(state, &account_id, |c| async move {
                    c.set_presence(&status).await.map(|_| None)
                })
                .await
            }
        }
    };

    match result {
        Ok(event_id) => CmdAckEvent {
            cmd_id,
            action,
            ok: true,
            event_id,
            error: None,
        },
        Err(err) => {
            error!(%cmd_id, %action, error = %err, "command dispatch failed");
            CmdAckEvent {
                cmd_id,
                action,
                ok: false,
                event_id: None,
                error: Some(err.to_string()),
            }
        }
    }
}

async fn with_hot_client<F, Fut>(
    state: &GatewayState,
    account_id: &str,
    op: F,
) -> anyhow::Result<Option<String>>
where
    F: FnOnce(Arc<crate::matrix_client::MatrixClientHandle>) -> Fut,
    Fut: std::future::Future<Output = anyhow::Result<Option<String>>>,
{
    state.pool.touch(account_id).await;
    let client = match state.pool.get_hot_client(account_id).await {
        Some(c) => c,
        None => {
            // Auto-wake if cold
            state.pool.wake(account_id, None).await?;
            state
                .pool
                .get_hot_client(account_id)
                .await
                .ok_or_else(|| anyhow::anyhow!("account {account_id} not available in hot pool"))?
        }
    };
    op(client).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::PoolPolicy;

    #[tokio::test]
    async fn dispatch_send_text_with_reply_and_send_reaction() {
        let dir = std::env::temp_dir().join("aimee_ipc_dispatch_test");
        let creds = dir.join("nonexistent_accounts.json");
        let (tx, rx) = mpsc::channel(16);
        let dedup = Arc::new(DedupAggregator::new(150, tx.clone()));
        let pool = Arc::new(PoolManager::new(
            4,
            "https://matrix.example.com".into(),
            dir.clone(),
            creds,
            Arc::clone(&dedup),
        ));
        let media = Arc::new(MediaBridge::new(dir));
        pool.register_account("@test-luna:matrix.example.com".into(), PoolPolicy::Pinned)
            .await;

        let state = GatewayState::new("tok".into(), pool, dedup, media, tx, rx);

        let reply_json = r#"{
            "cmd_id": "cmd_reply_1",
            "action": "room.send_text",
            "account_id": "@test-luna:matrix.example.com",
            "room_id": "!grp:matrix.example.com",
            "text": "我也去！",
            "reply_to": "$orig_evt_1"
        }"#;
        let reply_cmd: OutboundAction = serde_json::from_str(reply_json).expect("valid send_text");
        let reply_ack = dispatch_command(&state, reply_cmd).await;
        assert!(reply_ack.ok);
        assert_eq!(reply_ack.cmd_id, "cmd_reply_1");
        assert_eq!(reply_ack.action, "room.send_text");
        assert!(reply_ack.event_id.is_some());

        let react_json = r#"{
            "cmd_id": "cmd_react_1",
            "action": "room.send_reaction",
            "account_id": "@test-luna:matrix.example.com",
            "room_id": "!grp:matrix.example.com",
            "event_id": "$orig_evt_1",
            "emoji": "🍿"
        }"#;
        let react_cmd: OutboundAction = serde_json::from_str(react_json).expect("valid reaction");
        let react_ack = dispatch_command(&state, react_cmd).await;
        assert!(react_ack.ok);
        assert_eq!(react_ack.cmd_id, "cmd_react_1");
        assert_eq!(react_ack.action, "room.send_reaction");
        assert!(react_ack.event_id.is_some());

        let bad_react_cmd = OutboundAction::RoomSendReaction {
            cmd_id: "cmd_react_bad".into(),
            account_id: "@test-luna:matrix.example.com".into(),
            room_id: "!grp:matrix.example.com".into(),
            event_id: "$orig_evt_1".into(),
            emoji: " ".into(),
        };
        let bad_ack = dispatch_command(&state, bad_react_cmd).await;
        assert!(!bad_ack.ok);
        assert!(bad_ack.error.is_some());
    }

    #[tokio::test]
    async fn dispatch_account_presence_skips_cold_offline_and_validates_status() {
        let dir = std::env::temp_dir().join("aimee_ipc_presence_test");
        let creds = dir.join("nonexistent_accounts.json");
        let (tx, rx) = mpsc::channel(16);
        let dedup = Arc::new(DedupAggregator::new(150, tx.clone()));
        let pool = Arc::new(PoolManager::new(
            4,
            "https://matrix.example.com".into(),
            dir.clone(),
            creds,
            Arc::clone(&dedup),
        ));
        let media = Arc::new(MediaBridge::new(dir));
        pool.register_account("@test-kai:matrix.example.com".into(), PoolPolicy::Auto)
            .await;

        let state = GatewayState::new("tok".into(), Arc::clone(&pool), dedup, media, tx, rx);

        // Cold account receiving offline presence must NOT be woken into hot pool
        let offline_cmd = OutboundAction::AccountPresence {
            cmd_id: "cmd_pres_off".into(),
            account_id: "@test-kai:matrix.example.com".into(),
            status: "offline".into(),
        };
        let offline_ack = dispatch_command(&state, offline_cmd).await;
        assert!(offline_ack.ok);
        assert!(pool.get_hot_client("@test-kai:matrix.example.com").await.is_none());

        // Online presence wakes the account and succeeds
        let online_cmd = OutboundAction::AccountPresence {
            cmd_id: "cmd_pres_on".into(),
            account_id: "@test-kai:matrix.example.com".into(),
            status: "online".into(),
        };
        let online_ack = dispatch_command(&state, online_cmd).await;
        assert!(online_ack.ok);
        assert!(pool.get_hot_client("@test-kai:matrix.example.com").await.is_some());

        // Invalid status must fail cleanly
        let bad_pres_cmd = OutboundAction::AccountPresence {
            cmd_id: "cmd_pres_bad".into(),
            account_id: "@test-kai:matrix.example.com".into(),
            status: "invisible".into(),
        };
        let bad_ack = dispatch_command(&state, bad_pres_cmd).await;
        assert!(!bad_ack.ok);
        assert!(bad_ack.error.is_some());
    }
}
