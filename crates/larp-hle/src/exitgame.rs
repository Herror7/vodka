// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from RicerBoy/DropItLikeItsHot v1.3.1 (39c04ba), including muhammed-aksoy's original pause-menu exit work.
//! The pause menu's "Exit Game" (build 1.0.2.1; larpcity/larp #613 by
//! muhammed-aksoy, GPL-3.0-or-later). Enabled by default. Set
//! `LARP_EXIT_GAME=0` to opt out. Build 1.0.2.1 only: on any other
//! build the hook is never placed and the interface file never patched.
//!
//! The title's interface has a whole quit path: the Game page's Exit item, a
//! "Quit Game" warning, then a `StateDispatchScriptEvent` that sends the
//! scripts `EXIT_GAME`. A console has nowhere to quit to, so there the scripts
//! load the last save again. Here the event ends the title the way the
//! window's close button does (`lifecycle::end_title`: suspended, the pipeline
//! cache saved, then the process ends), and the scripts never get it.
//!
//! How: that state's enter function (slot 8 of its vtable) builds the event
//! from the state and hands the state's hash (`+0x20`) to the script event
//! manager. The slot gets ours, which ends the title for `EXIT_GAME` and calls
//! the title's function for every other event (Store, Photo Mode, New Game).
//!
//! The item itself shows only while `pause_menu.DataProvider.ExitGameVisible`
//! is true, which a console build never sets. That binding is text in the
//! pause menu's interface file (`pause_menu/screens/root/pause_menu_main`),
//! which the title reads through DirectStorage: when an inflated read holds
//! the Exit item's binding exactly as the file has it (the length-prefixed
//! path, then `PREFAB_List_Item_Exit`), [`patch_inflated`] makes it bind to
//! `SavingAvailable` (as long a name), so the item shows whenever the game can
//! be saved, as Save does. Those 15 bytes in memory are all that changes, and
//! only once the slot is ours.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const PREFERRED: usize = 0x1_4000_0000;
/// `StateDispatchScriptEvent`'s vtable, slot 8 (RVA).
const SLOT: usize = 0x062f_1010;
/// The function that slot holds: builds the event and dispatches it (RVA).
const ENTER: usize = 0x027d_d320;
/// `push rsi; push rdi; sub rsp,38h; lea rdi,[rsp+20h]`.
const ENTER_PROLOGUE: [u8; 11] = [
    0x56, 0x57, 0x48, 0x83, 0xEC, 0x38, 0x48, 0x8D, 0x7C, 0x24, 0x20,
];
/// Where the state keeps the event's hash.
const HASH_AT: usize = 0x20;
/// joaat("EXIT_GAME").
const EXIT_GAME: u32 = 0xF352_993A;
/// The Exit item's binding as the interface file holds it: a string (`fd ff`,
/// length with its NUL), the item's other fields, then the item's name.
const EXIT_BINDING: &[u8] = b"\xfd\xff\x28\x00\x00\x00pause_menu.DataProvider.ExitGameVisible\x00\
\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\x0e\x00\x00\x00\x00\x00\x00\x00\
\xfd\xff\x16\x00\x00\x00PREFAB_List_Item_Exit";
/// Where `ExitGameVisible` starts in it, and what it becomes.
const NAME_AT: usize = 6 + "pause_menu.DataProvider.".len();
const BOUND_TO: &[u8; 15] = b"SavingAvailable";
/// The largest inflated read looked at: the title reads its archives' files
/// in chunks of 64 KiB.
const LOOKED_AT: usize = 0x1_0000;

/// The slot is ours: the item may be shown.
static ON: AtomicBool = AtomicBool::new(false);
/// The title's enter function.
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

type Enter = unsafe extern "system" fn(*mut u8);

/// An explicit override must be recognized to enable the feature.
fn wanted() -> bool {
    let text = std::env::var("LARP_EXIT_GAME").ok();
    wanted_by(text.as_deref())
}

fn wanted_by(text: Option<&str>) -> bool {
    matches!(
        text.map(|t| t.trim().to_ascii_lowercase()).as_deref(),
        None | Some("1" | "on" | "true" | "yes")
    )
}

#[cfg(test)]
#[test]
fn exit_defaults_on_and_respects_overrides() {
    assert!(wanted_by(None));
    assert!(!wanted_by(Some("default")));
    assert!(wanted_by(Some(" 1 ")));
    assert!(wanted_by(Some("on")));
    assert!(!wanted_by(Some("0")));
    assert!(!wanted_by(Some("typo")));
}

unsafe extern "system" fn entered(state: *mut u8) {
    // SAFETY: the title calls slot 8 with its state object, which holds the hash at +0x20.
    let hash = unsafe { state.add(HASH_AT).cast::<u32>().read_unaligned() };
    if hash == EXIT_GAME {
        tracing::info!(
            "pause menu: Exit Game chosen; ending the title as its window's close button does"
        );
        crate::modules::lifecycle::end_title("Exit Game in the pause menu", Box::new(|| {}));
        return;
    }
    // SAFETY: the function the slot held, called as the title would have.
    unsafe { std::mem::transmute::<usize, Enter>(ORIGINAL.load(Ordering::Acquire))(state) }
}

/// Puts [`entered`] in the slot when enabled and the image is build 1.0.2.1
/// (`blake3_hex`, and the slot holds the expected function with its prologue).
///
/// # Safety
/// `base` is the mapped, relocated title image and no title thread runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize) {
    if !wanted() {
        return;
    }
    if blake3_hex != crate::mouselook::BUILD {
        tracing::warn!("pause menu: Exit Game is for game build 1.0.2.1 only; left to the title");
        return;
    }
    let slot = (base + SLOT) as *mut usize;
    // SAFETY: the caller's promise; both RVAs lie inside the image of this build.
    let (held, prologue) = unsafe {
        (
            slot.read_unaligned(),
            std::slice::from_raw_parts((base + ENTER) as *const u8, ENTER_PROLOGUE.len()),
        )
    };
    if held != base + ENTER || prologue != ENTER_PROLOGUE {
        tracing::warn!(
            held = format_args!("{:#x}", held.wrapping_sub(base) + PREFERRED),
            "pause menu: the script event state differs; Exit Game is left to the title"
        );
        return;
    }
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let mut old = 0u32;
    // SAFETY: one pointer-sized slot of the image's read-only data.
    if unsafe { VirtualProtect(slot.cast(), 8, PAGE_READWRITE, &mut old) } == 0 {
        tracing::warn!(
            "pause menu: the script event state's slot could not be made writable; Exit Game is left to the title"
        );
        return;
    }
    ORIGINAL.store(held, Ordering::Release);
    // SAFETY: the slot is writable now; no title thread runs yet.
    unsafe {
        slot.write_unaligned(entered as Enter as usize);
        VirtualProtect(slot.cast(), 8, old, &mut old);
    }
    ON.store(true, Ordering::Release);
    tracing::info!(
        slot = format_args!("{:#x}", PREFERRED + SLOT),
        "pause menu: Exit Game ends the title (exit_game)"
    );
}

/// Makes the Exit item bind to `SavingAvailable` when `out`, an inflated
/// DirectStorage read, holds its binding exactly as the interface file does.
pub fn patch_inflated(out: &mut [u8]) {
    if !ON.load(Ordering::Acquire) {
        return;
    }
    if bind_exit(out) {
        tracing::info!(
            "pause menu: the Game page shows its Exit item (ExitGameVisible bound to SavingAvailable)"
        );
    }
}

/// The rewrite of [`patch_inflated`]; whether the binding was found.
fn bind_exit(out: &mut [u8]) -> bool {
    if out.len() < EXIT_BINDING.len() || out.len() > LOOKED_AT {
        return false;
    }
    static FINDER: std::sync::OnceLock<memchr::memmem::Finder<'static>> =
        std::sync::OnceLock::new();
    let finder = FINDER.get_or_init(|| memchr::memmem::Finder::new(EXIT_BINDING));
    let Some(at) = finder.find(&*out) else {
        return false;
    };
    out[at + NAME_AT..][..BOUND_TO.len()].copy_from_slice(BOUND_TO);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_exit_binding_is_rewritten_in_place_and_nothing_else() {
        let mut read = b"head".to_vec();
        read.extend_from_slice(EXIT_BINDING);
        read.extend_from_slice(b"tail");
        let before = read.clone();
        assert!(bind_exit(&mut read));
        assert_eq!(read.len(), before.len());
        let name = 4 + NAME_AT;
        assert_eq!(&read[name..name + 15], BOUND_TO);
        assert_eq!(read[..name], before[..name]);
        assert_eq!(read[name + 15..], before[name + 15..]);
        // Already rewritten, or another file: left alone.
        assert!(!bind_exit(&mut read));
        assert!(!bind_exit(&mut b"nothing to see".to_vec()));
    }

    #[test]
    fn the_name_it_becomes_is_as_long() {
        assert_eq!(BOUND_TO.len(), "ExitGameVisible".len());
        assert_eq!(&EXIT_BINDING[NAME_AT..NAME_AT + 15], b"ExitGameVisible");
    }

    #[test]
    fn rejects_near_matches_truncated_reads_and_oversized_reads() {
        for i in 0..EXIT_BINDING.len() {
            let mut corrupt = EXIT_BINDING.to_vec();
            corrupt[i] ^= 1;
            assert!(!bind_exit(&mut corrupt));
            let mut partial = EXIT_BINDING[..i].to_vec();
            assert!(!bind_exit(&mut partial));
        }
        let mut large = EXIT_BINDING.to_vec();
        large.resize(LOOKED_AT + 1, 0);
        assert!(!bind_exit(&mut large));
    }
}
