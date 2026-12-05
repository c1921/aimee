#![recursion_limit = "256"]

pub mod dedup;
pub mod ipc;
pub mod matrix_client;
pub mod media;
pub mod pool;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use axum::routing::get;
use axum::Router;
use tokio::sync::mpsc;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

use crate::dedup::DedupAggregator;
use crate::ipc::{health_handler, ws_handler, GatewayState, InboundEnvelope};
use crate::media::MediaBridge;
use crate::pool::{PoolManager, PoolPolicy};

#[derive(Debug, Clone)]
pub struct GatewayConfig {
    pub host: String,
    pub port: u16,
    pub ipc_token: String,
    pub homeserver_url: String,
    pub max_hot_pool: usize,
    pub dedup_window_ms: u64,
    pub crypto_stores_dir: PathBuf,
    pub media_tmp_dir: PathBuf,
    pub credentials_path: PathBuf,
    pub boot_accounts: Vec<String>,
}

impl GatewayConfig {
    pub fn from_env() -> Result<Self> {
        let _ = dotenvy::dotenv();
        Ok(Self {
            host: std::env::var("AIMEE_GATEWAY_HOST").unwrap_or_else(|_| "127.0.0.1".to_string()),
            port: std::env::var("AIMEE_GATEWAY_PORT")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(8765),
            ipc_token: std::env::var("AIMEE_IPC_TOKEN")
                .unwrap_or_else(|_| "dev-secret-token-change-me".to_string()),
            homeserver_url: std::env::var("AIMEE_HOMESERVER_URL")
                .unwrap_or_else(|_| "https://matrix.yourdomain.com".to_string()),
            max_hot_pool: std::env::var("AIMEE_POOL_MAX_HOT")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(10)
                .clamp(1, 10),
            dedup_window_ms: std::env::var("AIMEE_DEDUP_WINDOW_MS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(150),
            crypto_stores_dir: PathBuf::from(
                std::env::var("AIMEE_CRYPTO_STORES_DIR")
                    .unwrap_or_else(|_| "./data/crypto_stores".to_string()),
            ),
            media_tmp_dir: PathBuf::from(
                std::env::var("AIMEE_MEDIA_TMP_DIR")
                    .unwrap_or_else(|_| "./data/media_tmp".to_string()),
            ),
            credentials_path: PathBuf::from(
                std::env::var("AIMEE_CREDENTIALS_PATH")
                    .unwrap_or_else(|_| "./data/crypto_stores/accounts.json".to_string()),
            ),
            boot_accounts: std::env::var("AIMEE_BOOT_ACCOUNTS")
                .unwrap_or_default()
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect(),
        })
    }
}

fn init_logging() {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("info,aimee_gateway=debug"));

    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .json()
        .with_current_span(false)
        .init();
}

#[tokio::main]
async fn main() -> Result<()> {
    init_logging();

    let config = GatewayConfig::from_env()?;
    tokio::fs::create_dir_all(&config.crypto_stores_dir).await?;
    tokio::fs::create_dir_all(&config.media_tmp_dir).await?;

    let (inbound_tx, inbound_rx) = mpsc::channel::<InboundEnvelope>(1024);
    let dedup = Arc::new(DedupAggregator::new(config.dedup_window_ms, inbound_tx.clone()));
    let pool = Arc::new(PoolManager::new(
        config.max_hot_pool,
        config.homeserver_url.clone(),
        config.crypto_stores_dir.clone(),
        config.credentials_path.clone(),
        Arc::clone(&dedup),
    ));
    let media = Arc::new(MediaBridge::new(config.media_tmp_dir.clone()));

    for account_id in &config.boot_accounts {
        pool.register_account(account_id.clone(), PoolPolicy::Pinned).await;
        match pool.wake(account_id, None).await {
            Ok(_) => info!(account_id = %account_id, "auto-woke boot account into hot pool"),
            Err(err) => error!(account_id = %account_id, error = %err, "failed to auto-wake boot account"),
        }
    }

    let state = Arc::new(GatewayState::new(
        config.ipc_token.clone(),
        pool,
        dedup,
        media,
        inbound_tx,
        inbound_rx,
    ));

    let app = Router::new()
        .route("/health", get(health_handler))
        .route("/ws", get(ws_handler))
        .with_state(state);

    let addr: SocketAddr = format!("{}:{}", config.host, config.port).parse()?;
    info!(%addr, max_hot_pool = config.max_hot_pool, dedup_window_ms = config.dedup_window_ms, "starting aimee-gateway");

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
