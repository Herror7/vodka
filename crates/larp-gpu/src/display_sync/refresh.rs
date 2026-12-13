//! GDI reports integer Hz. Match the game's monitor to the active
//! display path for its fractional rate. Keep GDI as the fallback.

use windows_sys::Win32::Devices::Display::{
    DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME, DISPLAYCONFIG_DEVICE_INFO_HEADER,
    DISPLAYCONFIG_MODE_INFO, DISPLAYCONFIG_PATH_INFO, DISPLAYCONFIG_SOURCE_DEVICE_NAME,
    DisplayConfigGetDeviceInfo, GetDisplayConfigBufferSizes, QDC_ONLY_ACTIVE_PATHS,
    QueryDisplayConfig,
};
use windows_sys::Win32::Foundation::{ERROR_INSUFFICIENT_BUFFER, ERROR_SUCCESS};

#[derive(Default)]
pub(crate) struct Cache {
    last: Option<([u16; 32], u32, Option<u32>)>,
}

impl Cache {
    /// A drag can generate many position changes on the same monitor.
    /// Query the active paths only on entering VRR, switching monitors
    /// or changing display settings.
    pub(crate) fn millihz(&mut self, device: &[u16; 32], nominal: u32) -> u32 {
        let fallback = nominal.saturating_mul(1_000);
        if super::requested() != super::Mode::Vrr || crate::host::on_wine() {
            return fallback;
        }
        self.lookup(device, nominal, active_rate)
            .unwrap_or(fallback)
    }

    fn lookup(
        &mut self,
        device: &[u16; 32],
        nominal: u32,
        query: impl FnOnce(&[u16; 32]) -> Option<u32>,
    ) -> Option<u32> {
        if let Some((name, hz, rate)) = self.last
            && name == *device
            && hz == nominal
        {
            return rate;
        }
        // Cache failures too. A driver without active path information
        // should not be queried again for each pixel of a window drag.
        let rate = query(device);
        self.last = Some((*device, nominal, rate));
        rate
    }
}

fn millihz(numerator: u32, denominator: u32) -> Option<u32> {
    let scaled = (u64::from(numerator) * 1_000).checked_div(u64::from(denominator))?;
    let rate = u32::try_from(scaled).ok()?;
    super::ceiling(rate).map(|_| rate)
}

fn active_rate(device: &[u16; 32]) -> Option<u32> {
    // The topology can change between sizing and reading it. Retry once.
    for _ in 0..2 {
        let (mut np, mut nm) = (0, 0);
        let flags = QDC_ONLY_ACTIVE_PATHS;
        // SAFETY: writable counts, then arrays of exactly those lengths.
        if unsafe { GetDisplayConfigBufferSizes(flags, &mut np, &mut nm) } != ERROR_SUCCESS
            || np == 0
            || nm == 0
        {
            return None;
        }
        let mut paths = vec![DISPLAYCONFIG_PATH_INFO::default(); np as usize];
        let mut modes = vec![DISPLAYCONFIG_MODE_INFO::default(); nm as usize];
        // SAFETY: both arrays stay live. Active paths require a null topology ID.
        match unsafe {
            QueryDisplayConfig(
                flags,
                &mut np,
                paths.as_mut_ptr(),
                &mut nm,
                modes.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        } {
            ERROR_INSUFFICIENT_BUFFER => continue,
            ERROR_SUCCESS => (),
            _ => return None,
        }
        let mut rate = None;
        for path in paths.iter().take(np as usize) {
            let mut source = DISPLAYCONFIG_SOURCE_DEVICE_NAME {
                header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
                    r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
                    size: size_of::<DISPLAYCONFIG_SOURCE_DEVICE_NAME>() as u32,
                    adapterId: path.sourceInfo.adapterId,
                    id: path.sourceInfo.id,
                },
                ..Default::default()
            };
            // SAFETY: the header starts a complete, writable source-name packet.
            if unsafe { DisplayConfigGetDeviceInfo(&raw mut source.header) } != 0
                || source.viewGdiDeviceName != *device
            {
                continue;
            }
            // Cloned displays can share a GDI source. Stay within both rates.
            let r = path.targetInfo.refreshRate;
            let hz = millihz(r.Numerator, r.Denominator)?;
            rate = Some(rate.map_or(hz, |old: u32| old.min(hz)));
        }
        return rate;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moves_reuse_timings_until_the_monitor_or_mode_changes() {
        let mut cache = Cache::default();
        let (a, b) = ([1; 32], [2; 32]);
        assert_eq!(cache.lookup(&a, 60, |_| Some(59_940)), Some(59_940));
        assert_eq!(
            cache.lookup(&a, 60, |_| panic!("queried on drag")),
            Some(59_940)
        );
        assert_eq!(cache.lookup(&b, 60, |_| Some(60_000)), Some(60_000));
        assert_eq!(cache.lookup(&b, 120, |_| Some(119_880)), Some(119_880));
        assert_eq!(cache.lookup(&a, 120, |_| None), None);
        assert_eq!(cache.lookup(&a, 120, |_| panic!("retried on drag")), None);
        cache = Cache::default();
        assert_eq!(cache.lookup(&a, 120, |_| Some(120_000)), Some(120_000));
    }

    #[test]
    fn fractional_rates_round_down_and_bad_timings_fall_back() {
        assert_eq!(millihz(60_000, 1_001), Some(59_940));
        assert_eq!(millihz(144_000, 1_001), Some(143_856));
        assert_eq!(millihz(240, 1), Some(240_000));
        assert_eq!(millihz(0, 0), None);
        assert_eq!(millihz(120, 0), None);
        assert_eq!(millihz(0, 1), None);
        assert_eq!(millihz(u32::MAX, 1), None);
    }
}
