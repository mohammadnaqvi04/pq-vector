
mod federated;
mod global;

pub use federated::{FederatedSearchBuilder, FederatedSearchResult, FederatedSearchStats, TimeRange};
pub use global::{GlobalIndex, GlobalIndexBuilder, GlobalSearchResult, GlobalSearchStats};
