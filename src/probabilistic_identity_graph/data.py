"""Synthetic clickstream generator with ground-truth identity labels.

The generator models the messy reality the companion essay describes:
some users log in (deterministic anchor available), some only ever
fingerprint passively, some share households (collisions on IP and
device fingerprint), and some browse from mobile carriers whose IPs
drift across sessions.

The returned events frame carries one row per page view, with columns
that downstream resolution code consumes. ``ground_truth_user_id`` is
the label held out for evaluation; production code never sees it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import hashlib
import numpy as np
import pandas as pd


@dataclass
class ClickstreamConfig:
    n_users: int = 1000
    n_devices: int = 2500
    household_share: float = 0.2
    mobile_ip_drift: float = 0.3
    login_share: float = 0.18
    events_per_device_mean: float = 6.0
    session_minutes_mean: float = 22.0
    seed: Optional[int] = 7
    n_browsers: int = 8
    n_os: int = 6
    fingerprint_noise: float = 0.05


_BROWSERS = [
    "Chrome/124.0",
    "Chrome/125.0",
    "Safari/17.4",
    "Safari/17.5",
    "Firefox/126.0",
    "Edge/124.0",
    "Brave/1.66",
    "SamsungBrowser/24.0",
]

_OS = [
    "Windows 11",
    "Windows 10",
    "macOS 14",
    "iOS 17.4",
    "Android 14",
    "Linux x86_64",
]

_LANGS = ["en-US", "en-GB", "de-DE", "fr-FR", "es-ES", "pt-BR", "ja-JP", "tr-TR"]


def _email_for_user(idx: int) -> str:
    """Stable synthetic email per user."""
    return f"user{idx:06d}@example.test"


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _assign_devices_to_users(
    rng: np.random.Generator, n_users: int, n_devices: int
) -> np.ndarray:
    """Each device is owned by exactly one ground-truth user.

    Roughly half of users get 1 device, the rest get 2-4 to capture
    the cross-device reality discussed in the essay.
    """
    if n_devices < n_users:
        raise ValueError("n_devices must be >= n_users.")
    owners = np.arange(n_users)  # each user has at least one device
    extra = n_devices - n_users
    # Skewed assignment: a fraction of users get extra devices.
    multi_share = 0.45
    n_multi = int(round(multi_share * n_users))
    multi_users = rng.choice(n_users, size=n_multi, replace=False)
    extra_assignments = rng.choice(multi_users, size=extra, replace=True)
    return np.concatenate([owners, extra_assignments])


def _household_groups(
    rng: np.random.Generator, n_users: int, household_share: float
) -> np.ndarray:
    """Assign each user to a household. ``household_share`` of users
    live in shared-IP households of size 2 to 4; the rest are alone.

    Returns an array of household ids of length ``n_users``.
    """
    households = np.arange(n_users)  # default: one household per user
    n_shared = int(round(household_share * n_users))
    if n_shared < 2:
        return households
    shared_idx = rng.choice(n_users, size=n_shared, replace=False)
    cursor = 0
    next_household_id = n_users  # use fresh ids for shared households
    while cursor < n_shared:
        size = int(rng.integers(2, 5))
        size = min(size, n_shared - cursor)
        for k in range(size):
            households[shared_idx[cursor + k]] = next_household_id
        cursor += size
        next_household_id += 1
    return households


def _ip_for_household(rng: np.random.Generator, household_id: int) -> str:
    """Deterministic public IP per household."""
    seed = (household_id * 2654435761) & 0xFFFFFFFF
    h = np.random.default_rng(seed)
    octets = h.integers(1, 254, size=4)
    return ".".join(str(int(x)) for x in octets)


def _drift_ip(rng: np.random.Generator, ip: str) -> str:
    """Mobile IP drift: change the last octet to a nearby value."""
    parts = ip.split(".")
    last = int(parts[-1])
    shift = int(rng.integers(-30, 31))
    parts[-1] = str(max(1, min(254, last + shift)))
    return ".".join(parts)


def _fingerprint_tokens(
    rng: np.random.Generator,
    device_id: int,
    browser: str,
    os: str,
    noise: float,
) -> List[str]:
    """Stable bag of canvas/WebGL/audio tokens per device.

    A small fraction of tokens are perturbed per session to model the
    real noise of canvas hashes across page loads.
    """
    base_seed = (device_id * 0x9E3779B1) & 0xFFFFFFFF
    base_rng = np.random.default_rng(base_seed)
    base_tokens = [
        f"canvas:{base_rng.integers(0, 1 << 20):x}",
        f"webgl:{base_rng.integers(0, 1 << 20):x}",
        f"audio:{base_rng.integers(0, 1 << 20):x}",
        f"fonts:{base_rng.integers(0, 1 << 16):x}",
        f"tz:{int(base_rng.integers(-12, 13))}",
        f"plugins:{base_rng.integers(0, 1 << 12):x}",
        f"colorDepth:{int(base_rng.choice([24, 30, 32]))}",
        f"screen:{int(base_rng.choice([1280, 1366, 1440, 1920, 2560, 3024]))}",
        f"hw:{int(base_rng.choice([4, 6, 8, 10, 12, 16]))}",
        f"browser:{browser}",
        f"os:{os}",
    ]
    # Per-session noise: replace a small fraction with random tokens.
    n_noisy = max(0, int(round(noise * len(base_tokens))))
    if n_noisy > 0:
        idx = rng.choice(len(base_tokens), size=n_noisy, replace=False)
        for j in idx:
            base_tokens[int(j)] = f"jitter:{int(rng.integers(0, 1 << 24)):x}"
    return base_tokens


def generate_clickstream(
    n_users: int = 1000,
    n_devices: int = 2500,
    household_share: float = 0.2,
    mobile_ip_drift: float = 0.3,
    login_share: float = 0.18,
    events_per_device_mean: float = 6.0,
    seed: Optional[int] = 7,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Generate synthetic clickstream with ground-truth identities.

    Parameters
    ----------
    n_users : int
        Number of underlying ground-truth users.
    n_devices : int
        Number of devices (must be >= n_users). Some users own more
        than one device; cross-device matching is the resolution job.
    household_share : float
        Share of users assigned to shared-IP households.
    mobile_ip_drift : float
        Share of devices whose IP drifts across sessions.
    login_share : float
        Share of devices that fire at least one logged-in event,
        producing a deterministic email/account anchor.
    events_per_device_mean : float
        Poisson mean for the number of events emitted by each device.
    seed : int, optional
        RNG seed for reproducibility.

    Returns
    -------
    events : DataFrame
        Columns include ``event_id``, ``device_id``, ``timestamp``,
        ``ip``, ``user_agent``, ``fingerprint_tokens``, ``email_hash``,
        ``account_id``, ``language``, ``geo_region``.
    ground_truth_user_id : Series
        True user id per event, indexed by ``event_id``.
    """
    cfg = ClickstreamConfig(
        n_users=n_users,
        n_devices=n_devices,
        household_share=household_share,
        mobile_ip_drift=mobile_ip_drift,
        login_share=login_share,
        events_per_device_mean=events_per_device_mean,
        seed=seed,
    )
    rng = np.random.default_rng(cfg.seed)

    device_to_user = _assign_devices_to_users(rng, cfg.n_users, cfg.n_devices)
    households = _household_groups(rng, cfg.n_users, cfg.household_share)

    # Per-device fixed properties.
    browsers = rng.choice(_BROWSERS, size=cfg.n_devices)
    oses = rng.choice(_OS, size=cfg.n_devices)
    langs = rng.choice(_LANGS, size=cfg.n_devices, p=_lang_weights())
    geo_regions = rng.choice(["NA", "EU", "APAC", "LATAM"], size=cfg.n_devices)
    is_mobile = np.array([("iOS" in o) or ("Android" in o) for o in oses])
    drifts = rng.random(cfg.n_devices) < cfg.mobile_ip_drift
    drift_flag = is_mobile & drifts

    # Logged-in devices: chosen with probability ``login_share``, but
    # the share is per-user, not per-device, so user-level coverage
    # also approximately matches the configured share.
    login_users = set(
        rng.choice(
            cfg.n_users,
            size=int(round(cfg.login_share * cfg.n_users)),
            replace=False,
        ).tolist()
    )

    rows = []
    event_id = 0
    base_time = pd.Timestamp("2024-09-01T08:00:00Z")

    for device_idx in range(cfg.n_devices):
        user_idx = int(device_to_user[device_idx])
        household_id = int(households[user_idx])
        base_ip = _ip_for_household(rng, household_id)
        n_events = int(max(1, rng.poisson(cfg.events_per_device_mean)))
        # Sessions: cluster events into 1-3 sessions per device.
        n_sessions = int(rng.integers(1, 4))
        events_per_session = max(1, n_events // n_sessions)
        session_starts = [
            base_time
            + pd.Timedelta(
                days=int(rng.integers(0, 60)),
                hours=int(rng.integers(0, 24)),
                minutes=int(rng.integers(0, 60)),
            )
            for _ in range(n_sessions)
        ]

        login_in_device = (
            (user_idx in login_users) and (rng.random() < 0.65)
        )
        email_hash = _sha256(_email_for_user(user_idx)) if login_in_device else None
        account_id = f"acct_{user_idx:06d}" if login_in_device else None

        for s_idx, s_start in enumerate(session_starts):
            session_ip = (
                _drift_ip(rng, base_ip) if drift_flag[device_idx] else base_ip
            )
            ev_this = (
                events_per_session
                if s_idx < n_sessions - 1
                else max(1, n_events - events_per_session * (n_sessions - 1))
            )
            for _ in range(ev_this):
                ts = s_start + pd.Timedelta(
                    minutes=int(rng.integers(0, 90))
                )
                tokens = _fingerprint_tokens(
                    rng,
                    device_idx,
                    str(browsers[device_idx]),
                    str(oses[device_idx]),
                    cfg.fingerprint_noise,
                )
                # Login does not fire on every page view, only some.
                fire_login = login_in_device and (rng.random() < 0.55)
                rows.append(
                    {
                        "event_id": f"e{event_id:08d}",
                        "device_id": f"d{device_idx:06d}",
                        "timestamp": ts,
                        "ip": session_ip,
                        "user_agent": f"{browsers[device_idx]} ({oses[device_idx]})",
                        "browser": str(browsers[device_idx]),
                        "os": str(oses[device_idx]),
                        "language": str(langs[device_idx]),
                        "geo_region": str(geo_regions[device_idx]),
                        "fingerprint_tokens": tokens,
                        "email_hash": email_hash if fire_login else None,
                        "account_id": account_id if fire_login else None,
                        "ground_truth_user_id": f"u{user_idx:06d}",
                    }
                )
                event_id += 1

    events = pd.DataFrame(rows)
    events.sort_values("timestamp", inplace=True)
    events.reset_index(drop=True, inplace=True)
    ground_truth = events.set_index("event_id")["ground_truth_user_id"].copy()
    return events.drop(columns=["ground_truth_user_id"]), ground_truth


def _lang_weights() -> np.ndarray:
    weights = np.array([0.34, 0.18, 0.12, 0.10, 0.09, 0.08, 0.05, 0.04])
    return weights / weights.sum()


__all__ = [
    "ClickstreamConfig",
    "generate_clickstream",
]
