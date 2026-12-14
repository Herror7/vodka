use super::tests::test_view;
use super::*;

#[test]
fn camera_controls_default_to_zero_and_reject_nonfinite_values() {
    let zero = CameraTuning {
        orbit: 0.0,
        stick_pitch: 0.0,
    };
    assert_eq!(CameraTuning::parse(None, None), zero);
    for invalid in ["", "bad", "NaN", "inf", "-inf", "1e999"] {
        assert_eq!(CameraTuning::parse(Some(invalid), Some(invalid)), zero);
    }
    assert_eq!(
        CameraTuning::parse(Some(" -0.4 "), Some("2")),
        CameraTuning {
            orbit: 0.0,
            stick_pitch: 1.0
        }
    );
    assert_eq!(
        CameraTuning::parse(Some(" 0.25 "), Some("-1")),
        CameraTuning {
            orbit: 0.25,
            stick_pitch: 0.0
        }
    );
}

const NOW: u64 = 33_000_000;

// Start with a level, stationary camera and calibrated devices. Both pending
// polls and the held stick contribute to the first predicted turn.
fn pose(orbit: Option<&str>, pitch: Option<&str>) -> (PoseTracker, View, ConsumedInput) {
    let mut tracker = PoseTracker::new(CameraTuning::parse(orbit, pitch));
    let view = test_view([5.0, 2.0, 1.0], 0.0, 0.0);
    let c = ConsumedInput {
        frame_ns: 30_000_000,
        mouse_ts: 29_000_000,
        stick_ts: 29_000_000,
        ..Default::default()
    };
    let prev = ConsumedInput {
        frame_ns: 10_000_000,
        ..c
    };
    tracker.predict(&view, prev, prev.frame_ns, 0, false);
    for _ in 0..24 {
        tracker.stick_yaw.measure(0.01, 0.01);
        tracker.stick_pitch.measure(0.01, -0.01);
        tracker.mouse_yaw.measure(10.0, 0.01);
        tracker.mouse_pitch.measure(10.0, -0.01);
    }
    tracker.consumed.stick_x = 1_000;
    tracker.consumed.stick_y = 500;
    tracker.stick_last_ts_ns = NOW - 1_000_000;
    tracker.stick_rx = 0.5;
    tracker.stick_ry = 0.5;
    tracker.orbit = Orbit {
        radius: 3.0,
        confidence: 1.0,
    };
    (tracker, view, c)
}

#[test]
fn pitch_scales_unconsumed_and_extrapolated_stick_motion_before_smoothing() {
    let predict = |pitch| {
        let (mut tracker, view, c) = pose(None, pitch);
        tracker.predict(&view, c, NOW, 0, false)
    };
    let full = predict(Some("1"));
    let half = predict(Some("0.5"));
    let flat = predict(Some("0"));
    assert!(full.raw[0] > 0.001 && full.raw[1] < -0.0005);
    assert_eq!(half.raw[1], full.raw[1] * 0.5);
    assert_eq!(flat.raw, [full.raw[0], 0.0]);
    assert!(flat.turn[0] > 0.0 && flat.turn[1] == 0.0);
    assert!(full.turn[1] < half.turn[1] && half.turn[1] < 0.0);
}

#[test]
fn disabled_vertical_stick_alone_cannot_arm_or_move_the_warp() {
    let (mut tracker, view, c) = pose(None, Some("0"));
    tracker.mouse_yaw.reset();
    tracker.mouse_pitch.reset();
    tracker.stick_yaw.reset();
    tracker.consumed.stick_x = 0;
    tracker.stick_rx = 0.0;
    let pred = tracker.predict(&view, c, NOW, 0, false);
    assert!(tracker.stick_pitch.is_trusted());
    assert!(!pred.trusted);
    assert_eq!(pred.turn, [0.0, 0.0]);
}

#[test]
fn pitch_off_keeps_newer_view_pitch_and_mouse_priority() {
    let (mut tracker, view, c) = pose(None, Some("0"));
    let next = ConsumedInput {
        frame_ns: NOW - 1_000_000,
        stick_y: 100,
        ..c
    };
    tracker.latest = Some((build_target_view(&view, 0.0, 0.001), next));
    let pred = tracker.predict(&view, c, NOW, 0, false);
    assert!(pred.newer && (pred.raw[1] - 0.001).abs() < 1e-12 && pred.turn[1] > 0.0);

    let mouse = |pitch, mixed: bool| {
        let (mut tracker, view, c) = pose(None, pitch);
        if !mixed {
            tracker.stick_last_ts_ns = 0;
            tracker.consumed = c;
        }
        tracker.push_mouse(NOW, 1, -1);
        tracker.predict(&view, c, NOW, 0, false)
    };
    let pure = mouse(Some("1"), false);
    assert!(pure.turn[0] > 0.0 && pure.turn[1] > 0.0);
    assert_eq!(mouse(Some("0"), false).turn, pure.turn);
    assert_eq!(mouse(Some("0"), true).turn, pure.turn);
}

#[test]
fn orbit_scales_translation_without_altering_rotation_or_training() {
    let target = |orbit| {
        let (mut tracker, view, c) = pose(orbit, Some("1"));
        let pred = tracker.predict(&view, c, NOW, 0, false);
        assert_eq!(tracker.orbit.effective(), 3.0);
        let warped = orbit_view(&view, pred.turn[0], pred.turn[1], pred.radius);
        observed_camera_delta(&view, &warped)
    };
    let (yaw, pitch, shift) = target(Some("1"));
    assert!(shift > 0.0 && shift < 0.05);
    assert_eq!(target(Some("0")), (yaw, pitch, 0.0));
    let (half_yaw, half_pitch, half_shift) = target(Some("0.5"));
    assert_eq!((half_yaw, half_pitch), (yaw, pitch));
    assert!((half_shift - shift * 0.5).abs() < 1e-12);
}
