"""Subscriber personas: the fake back-office data the mock tools read."""

import json
from pathlib import Path

from pydantic import BaseModel


class Speedtest(BaseModel):
    when: str
    via: str  # "ethernet" or "wifi"
    mbps: float


class LineState(BaseModel):
    sync_events_2h: int
    snr_margin_db: float | None = None  # DSL only
    snr_variation_db: float | None = None  # DSL only
    crc_per_min: float
    fec_per_min: float
    attenuation_db: float | None = None  # DSL only
    offer_down_mbps: float
    provisioned_down_mbps: float
    uptime_hours: float
    firmware: str
    speedtests: list[Speedtest] = []


class MobileState(BaseModel):
    volte_enabled: bool
    vowifi_enabled: bool
    five_g_enabled: bool
    area_incident: str | None
    prb_utilization_pct: float
    rsrp_dbm: float
    sinr_db: float
    handover_fail_pct: float
    sim_auth_errors_24h: int


class BillingState(BaseModel):
    mandate_status: str = "active"  # "active" or "expired"
    last_debit_result: str = "ok"  # "ok" or "rejected"
    rejection_reason: str | None = None
    outstanding_eur: float = 0.0
    suspension: str = "none"  # "none" or "partial"
    suspension_reason: str | None = None  # "unpaid" or "account_anomaly"
    portal_lag_minutes: int = 0
    iban_valid: bool = True


class Subscriber(BaseModel):
    id: str
    name: str
    offer: str
    city: str
    scenario: str = ""
    freebox_model: str | None = None
    technology: str | None = None  # "FTTH" or "xDSL"
    phone: str | None = None
    line: LineState | None = None
    mobile: MobileState | None = None
    billing: BillingState = BillingState()  # default: everything paid

    def boost_tags(self) -> tuple[str, ...]:
        """Tags used to boost search results for this subscriber's equipment."""
        return (self.freebox_model,) if self.freebox_model else ()


def load_subscribers(path: Path) -> dict[str, Subscriber]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {s["id"]: Subscriber.model_validate(s) for s in data["subscribers"]}
