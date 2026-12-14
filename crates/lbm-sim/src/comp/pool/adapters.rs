//! Process-wide names, run-local devices. No factory runs under the registry lock.

use std::collections::BTreeMap;
use std::sync::RwLock;

use lbm_pool::compute::SharedDevice;

use super::{Config, PoolDevice, SimError, gpu_count};

pub type AdapterFactory = fn(u32) -> Result<SharedDevice, SimError>;

static FACTORIES: RwLock<BTreeMap<&'static str, AdapterFactory>> = RwLock::new(BTreeMap::new());

/// Register once before selecting devices. A factory opens one independent mapping
/// domain per pool. The same pair survives measurement, stepping and restore.
pub fn register_adapter(name: &'static str, factory: AdapterFactory) -> Result<(), SimError> {
    let mut factories = FACTORIES.write().expect("adapter registry");
    if matches!(name, "cpu" | "gpu")
        || !name.starts_with(|c: char| c.is_ascii_lowercase())
        || !name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
        || factories.contains_key(name)
    {
        return Err(SimError::Invalid(format!(
            "invalid or reserved pool adapter '{name}'"
        )));
    }
    factories.insert(name, factory);
    Ok(())
}

fn lookup(name: &str) -> Result<(&'static str, AdapterFactory), SimError> {
    FACTORIES
        .read()
        .expect("adapter registry")
        .get_key_value(name)
        .map(|(&key, &factory)| (key, factory))
        .ok_or_else(|| SimError::Invalid(format!("devices.pool: unregistered adapter '{name}'")))
}

pub(super) fn configured(config: &Config) -> Result<Vec<PoolDevice>, SimError> {
    let list = config
        .devices
        .pool_entries()
        .map_err(|e| SimError::Invalid(format!("devices.pool: {e}")))?;
    let mut devices = Vec::with_capacity(list.len());
    for (kind, index) in list {
        let d = match (kind, index) {
            ("cpu", None) => PoolDevice::Cpu,
            ("cpu", Some(node)) => PoolDevice::CpuNode(node),
            ("gpu", Some(index)) => {
                if index as i32 >= gpu_count()? {
                    return Err(SimError::Invalid(format!(
                        "devices.pool: CUDA device {index} is unavailable"
                    )));
                }
                PoolDevice::Gpu(index as i32)
            }
            (name, Some(index)) => PoolDevice::Adapter(lookup(name)?.0, index),
            _ => {
                return Err(SimError::Invalid(
                    "devices.pool: missing device index".into(),
                ));
            }
        };
        devices.push(d);
    }
    Ok(devices)
}

pub(super) fn open(devices: &[PoolDevice]) -> Result<Vec<Option<SharedDevice>>, SimError> {
    let mut pairs = Vec::with_capacity(devices.len());
    for (i, &device) in devices.iter().enumerate() {
        let pair = match device {
            PoolDevice::Adapter(name, id) => {
                if devices[..i].contains(&device) {
                    return Err(SimError::Invalid(format!("duplicate adapter {name}:{id}")));
                }
                let (_, factory) = lookup(name)?;
                Some(factory(id)?)
            }
            _ => None,
        };
        pairs.push(pair);
    }
    Ok(pairs)
}
