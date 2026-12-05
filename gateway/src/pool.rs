use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;
use tracing::{info, warn};

use crate::dedup::DedupAggregator;
use crate::matrix_client::{load_account_session, AccountSession, MatrixClientHandle};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolPolicy {
    Pinned,
    Auto,
    Disabled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolState {
    Hot,
    Cold,
}

#[derive(Debug, Clone)]
pub struct AccountEntry {
    pub account_id: String,
    pub policy: PoolPolicy,
    pub state: PoolState,
    pub client: Option<Arc<MatrixClientHandle>>,
}

#[derive(Debug)]
struct PoolInner {
    max_hot: usize,
    entries: HashMap<String, AccountEntry>,
    /// LRU order of currently hot `Auto` accounts (front = oldest, back = most recently used).
    lru_auto: VecDeque<String>,
}

/// Manages the hot/cold Matrix client pool (hard cap <= 10 hot accounts).
pub struct PoolManager {
    homeserver_url: String,
    crypto_stores_dir: PathBuf,
    credentials_path: PathBuf,
    dedup: Arc<DedupAggregator>,
    inner: Mutex<PoolInner>,
}

impl PoolManager {
    pub fn new(
        max_hot: usize,
        homeserver_url: String,
        crypto_stores_dir: PathBuf,
        credentials_path: PathBuf,
        dedup: Arc<DedupAggregator>,
    ) -> Self {
        Self {
            homeserver_url,
            crypto_stores_dir,
            credentials_path,
            dedup,
            inner: Mutex::new(PoolInner {
                max_hot: max_hot.clamp(1, 10),
                entries: HashMap::new(),
                lru_auto: VecDeque::new(),
            }),
        }
    }

    pub async fn register_account(&self, account_id: String, policy: PoolPolicy) {
        let mut inner = self.inner.lock().await;
        inner.entries.entry(account_id.clone()).or_insert(AccountEntry {
            account_id,
            policy,
            state: PoolState::Cold,
            client: None,
        });
    }

    /// Touch an account in the LRU queue whenever it participates in activity.
    pub async fn touch(&self, account_id: &str) {
        let mut inner = self.inner.lock().await;
        if let Some(pos) = inner.lru_auto.iter().position(|id| id == account_id) {
            inner.lru_auto.remove(pos);
            inner.lru_auto.push_back(account_id.to_string());
        }
    }

    /// Wake an account into the hot pool. Evicts the oldest non-pinned `Auto` account if at capacity.
    /// Returns the evicted `account_id` if an eviction occurred.
    pub async fn wake(&self, account_id: &str, session: Option<AccountSession>) -> Result<Option<String>> {
        let mut inner = self.inner.lock().await;

        let policy = inner
            .entries
            .get(account_id)
            .map(|e| e.policy)
            .unwrap_or(PoolPolicy::Auto);

        if policy == PoolPolicy::Disabled {
            bail!("account {account_id} is disabled and cannot be woken");
        }

        if let Some(entry) = inner.entries.get(account_id) {
            if entry.state == PoolState::Hot {
                if policy == PoolPolicy::Auto {
                    if let Some(pos) = inner.lru_auto.iter().position(|id| id == account_id) {
                        inner.lru_auto.remove(pos);
                    }
                    inner.lru_auto.push_back(account_id.to_string());
                }
                return Ok(None);
            }
        }

        let hot_count = inner
            .entries
            .values()
            .filter(|e| e.state == PoolState::Hot)
            .count();

        let mut evicted: Option<String> = None;
        if hot_count >= inner.max_hot {
            if let Some(victim_id) = inner.lru_auto.pop_front() {
                if let Some(victim) = inner.entries.get_mut(&victim_id) {
                    if let Some(client) = victim.client.take() {
                        client.stop_sync().await;
                    }
                    victim.state = PoolState::Cold;
                    warn!(evicted_account = %victim_id, waking_account = %account_id, "evicted LRU account from hot pool");
                    evicted = Some(victim_id);
                }
            } else {
                bail!("hot pool full ({}) and all hot accounts are pinned", inner.max_hot);
            }
        }

        let resolved_session = match session {
            Some(s) => Some(s),
            None => load_account_session(&self.credentials_path, account_id).await?,
        };

        let store_dir = self
            .crypto_stores_dir
            .join(sanitize_account_dir(account_id));
        let client = Arc::new(
            MatrixClientHandle::restore_or_init(
                account_id.to_string(),
                self.homeserver_url.clone(),
                store_dir,
                resolved_session,
            )
            .await?,
        );
        client.start_sync(Arc::clone(&self.dedup)).await?;

        inner.entries.insert(
            account_id.to_string(),
            AccountEntry {
                account_id: account_id.to_string(),
                policy,
                state: PoolState::Hot,
                client: Some(client),
            },
        );

        if policy == PoolPolicy::Auto {
            inner.lru_auto.push_back(account_id.to_string());
        }

        info!(account_id = %account_id, "woke account into hot pool");
        Ok(evicted)
    }

    pub async fn sleep(&self, account_id: &str) -> Result<bool> {
        let mut inner = self.inner.lock().await;
        if let Some(pos) = inner.lru_auto.iter().position(|id| id == account_id) {
            inner.lru_auto.remove(pos);
        }

        let Some(entry) = inner.entries.get_mut(account_id) else {
            return Ok(false);
        };

        if entry.state == PoolState::Cold {
            return Ok(false);
        }

        if let Some(client) = entry.client.take() {
            client.stop_sync().await;
        }
        entry.state = PoolState::Cold;
        info!(account_id = %account_id, "put account to sleep in cold pool");
        Ok(true)
    }

    pub async fn get_hot_client(&self, account_id: &str) -> Option<Arc<MatrixClientHandle>> {
        let inner = self.inner.lock().await;
        inner
            .entries
            .get(account_id)
            .filter(|e| e.state == PoolState::Hot)
            .and_then(|e| e.client.clone())
    }

    pub async fn hot_account_ids(&self) -> Vec<String> {
        let inner = self.inner.lock().await;
        inner
            .entries
            .values()
            .filter(|e| e.state == PoolState::Hot)
            .map(|e| e.account_id.clone())
            .collect()
    }
}

fn sanitize_account_dir(account_id: &str) -> String {
    account_id
        .trim_start_matches('@')
        .split(':')
        .next()
        .unwrap_or("unknown")
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn lru_evicts_oldest_auto_and_skips_pinned() {
        let dir = std::env::temp_dir().join("aimee_pool_test");
        let creds = dir.join("nonexistent_accounts.json");
        let (tx, _rx) = tokio::sync::mpsc::channel(16);
        let dedup = Arc::new(DedupAggregator::new(150, tx));
        let pool = PoolManager::new(2, "https://example.org".into(), dir, creds, dedup);

        pool.register_account("@pinned:example.org".into(), PoolPolicy::Pinned).await;
        pool.register_account("@a:example.org".into(), PoolPolicy::Auto).await;
        pool.register_account("@b:example.org".into(), PoolPolicy::Auto).await;

        assert_eq!(pool.wake("@pinned:example.org", None).await.unwrap(), None);
        assert_eq!(pool.wake("@a:example.org", None).await.unwrap(), None);
        let evicted = pool.wake("@b:example.org", None).await.unwrap();
        assert_eq!(evicted.as_deref(), Some("@a:example.org"));

        let hot = pool.hot_account_ids().await;
        assert!(hot.contains(&"@pinned:example.org".to_string()));
        assert!(hot.contains(&"@b:example.org".to_string()));
        assert!(!hot.contains(&"@a:example.org".to_string()));
    }
}
