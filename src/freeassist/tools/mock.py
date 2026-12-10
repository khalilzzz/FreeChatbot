"""Mock implementations of Free's internal tools.

Each tool reads the subscriber persona and applies a simple threshold, the way a real
monitoring check would. Diagnostic checks set `finding=True` when they see the pattern
their tree branch expects (e.g. CRC spikes for "line unstable").

Tool names and parameters match diagnoses.json exactly (a test checks this). Some
parameters (e.g. `metrics`) are accepted only to match the tree: the mocks return everything.
Summaries are in French: the advisor reads them during the call.
"""

import sqlite3
import unicodedata
from datetime import timedelta

from freeassist.tools.base import ToolContext, ToolError, ToolResult, tool
from freeassist.tools.subscribers import LineState, MobileState

# Thresholds (illustrative values, not Free's real alarm levels).
MAX_SYNC_EVENTS_2H = 3
MAX_CRC_PER_MIN = 10
MAX_SNR_VARIATION_DB = 3
PROFILE_TOLERANCE = 0.9  # provisioned rate below 90% of the offer = provisioning issue
WIFI_RATIO = 0.3  # Wi-Fi below 30% of Ethernet = local Wi-Fi problem
MAX_PRB_PCT = 85  # cell resource usage above this = congestion
MIN_SINR_DB, MIN_RSRP_DBM, MAX_HANDOVER_FAIL_PCT = 3, -110, 5
PORTAL_LAG_ALERT_MIN = 30
APPOINTMENT_POLICY = (
    "Présence obligatoire sur tout le créneau. Modification/annulation au moins 8 h avant "
    "(Espace Abonné ou 3244). Tout RDV non honoré est facturé (art.755)."
)


def _line(ctx: ToolContext) -> LineState:
    if ctx.subscriber.line is None:
        raise ToolError("aucune ligne fixe pour cet abonné")
    return ctx.subscriber.line


def _mobile(ctx: ToolContext) -> MobileState:
    if ctx.subscriber.mobile is None:
        raise ToolError("aucune ligne mobile pour cet abonné")
    return ctx.subscriber.mobile


# ---------------------------------------------------------------- fixed line


@tool("Fixed line sync status, uptime and technology.")
def check_line_status(ctx: ToolContext) -> ToolResult:
    line = _line(ctx)
    tech = ctx.subscriber.technology or "?"
    return ToolResult(
        f"Ligne {tech} synchronisée, uptime {line.uptime_hours:.0f} h, "
        f"{line.sync_events_2h} désynchro(s) sur 2 h",
        {
            "technology": tech,
            "uptime_hours": line.uptime_hours,
            "sync_events_2h": line.sync_events_2h,
        },
    )


@tool("Line quality metrics (resyncs, SNR, CRC/FEC errors, attenuation).")
def line_metrics(
    ctx: ToolContext, window_minutes: int = 120, metrics: list[str] | None = None
) -> ToolResult:
    line = _line(ctx)
    unstable = (
        line.sync_events_2h > MAX_SYNC_EVENTS_2H
        or line.crc_per_min > MAX_CRC_PER_MIN
        or (line.snr_variation_db or 0) > MAX_SNR_VARIATION_DB
    )
    parts = [f"{line.sync_events_2h} désynchros", f"CRC {line.crc_per_min:.0f}/min"]
    if line.snr_variation_db is not None:
        parts.append(f"variation SNR {line.snr_variation_db:.1f} dB")
    verdict = "instable" if unstable else "stable"
    return ToolResult(
        f"Ligne {verdict} sur {window_minutes} min : " + ", ".join(parts),
        line.model_dump(exclude={"speedtests"}),
        finding=unstable,
    )


@tool("Speed test history: compares Ethernet and Wi-Fi results.")
def speedtest_history(ctx: ToolContext, days: int = 7) -> ToolResult:
    line = _line(ctx)
    eth = [t.mbps for t in line.speedtests if t.via == "ethernet"]
    wifi = [t.mbps for t in line.speedtests if t.via == "wifi"]
    avg_eth = sum(eth) / len(eth) if eth else None
    avg_wifi = sum(wifi) / len(wifi) if wifi else None
    # Pattern expected by the "line stable" branch: Ethernet fine, only Wi-Fi is slow.
    wifi_only = bool(avg_eth and avg_wifi and avg_wifi < WIFI_RATIO * avg_eth)

    def fmt(v: float | None) -> str:
        return f"{v:.0f} Mb/s" if v is not None else "n/a"

    return ToolResult(
        f"{days} j : Ethernet moy. {fmt(avg_eth)}, Wi-Fi moy. {fmt(avg_wifi)}"
        + (" -> dégradation limitée au Wi-Fi" if wifi_only else ""),
        {"tests": [t.model_dump() for t in line.speedtests]},
        finding=wifi_only,
    )


@tool("Provisioned access profile vs the subscribed offer.")
def check_access_profile(ctx: ToolContext, fields: list[str] | None = None) -> ToolResult:
    line = _line(ctx)
    capped = line.provisioned_down_mbps < PROFILE_TOLERANCE * line.offer_down_mbps
    return ToolResult(
        f"Profil provisionné {line.provisioned_down_mbps:.0f} Mb/s pour une offre à "
        f"{line.offer_down_mbps:.0f} Mb/s"
        + (" -> anomalie de provisioning" if capped else " (OK)"),
        {
            "provisioned_down_mbps": line.provisioned_down_mbps,
            "offer_down_mbps": line.offer_down_mbps,
        },
        finding=capped,
    )


@tool("Ping the subscriber's Freebox: reachability, uptime, firmware.")
def ping_freebox(ctx: ToolContext) -> ToolResult:
    line = _line(ctx)
    model = ctx.subscriber.freebox_model or "Freebox"
    return ToolResult(
        f"{model} joignable (latence 12 ms), uptime {line.uptime_hours:.0f} h, "
        f"firmware {line.firmware}",
        {"reachable": True, "latency_ms": 12, "firmware": line.firmware},
    )


@tool("Push the access profile again to the Freebox (it restarts).", side_effect=True)
def refresh_config(ctx: ToolContext) -> ToolResult:
    _line(ctx)
    return ToolResult(
        "Configuration renvoyée vers la Freebox : redémarrage automatique sous 2 min",
        {"status": "pushed"},
    )


# ---------------------------------------------------------------- mobile


@tool("Known network incidents around the subscriber.")
def network_incident_check(
    ctx: ToolContext, radius_km: int = 5, services: list[str] | None = None
) -> ToolResult:
    incident = _mobile(ctx).area_incident
    return ToolResult(
        f"Incident à moins de {radius_km} km : {incident}"
        if incident
        else f"Aucun incident connu à moins de {radius_km} km",
        {"incident": incident},
        finding=incident is not None,
    )


@tool("Load of the serving cell(s) at peak time.")
def cell_capacity_snapshot(
    ctx: ToolContext, window_minutes: int = 60, kpis: list[str] | None = None
) -> ToolResult:
    prb = _mobile(ctx).prb_utilization_pct
    congested = prb > MAX_PRB_PCT
    return ToolResult(
        f"Charge cellule (PRB) {prb:.0f} %" + (" -> congestion" if congested else " (normal)"),
        {"prb_utilization_pct": prb},
        finding=congested,
    )


@tool("Radio quality: RSRP, SINR, handover failures.")
def radio_quality_check(ctx: ToolContext, metrics: list[str] | None = None) -> ToolResult:
    m = _mobile(ctx)
    bad = (
        m.sinr_db < MIN_SINR_DB
        or m.rsrp_dbm < MIN_RSRP_DBM
        or m.handover_fail_pct > MAX_HANDOVER_FAIL_PCT
    )
    return ToolResult(
        f"RSRP {m.rsrp_dbm:.0f} dBm, SINR {m.sinr_db:.0f} dB, échecs handover "
        f"{m.handover_fail_pct:.1f} %" + (" -> qualité radio dégradée" if bad else " (correct)"),
        {"rsrp_dbm": m.rsrp_dbm, "sinr_db": m.sinr_db, "handover_fail_pct": m.handover_fail_pct},
        finding=bad,
    )


@tool("Voice/data features provisioned on the mobile line (VoLTE, VoWiFi, 5G).")
def check_subscriber_features(ctx: ToolContext, features: list[str] | None = None) -> ToolResult:
    m = _mobile(ctx)
    state = {"volte": m.volte_enabled, "vowifi": m.vowifi_enabled, "5g": m.five_g_enabled}
    text = ", ".join(f"{k.upper()} {'actif' if v else 'INACTIF'}" for k, v in state.items())
    return ToolResult(text, state, finding=not m.volte_enabled)


@tool("SIM card health: authentication errors, SIM swaps.")
def sim_health_check(ctx: ToolContext, checks: list[str] | None = None) -> ToolResult:
    errors = _mobile(ctx).sim_auth_errors_24h
    return ToolResult(
        f"{errors} erreur(s) d'authentification SIM sur 24 h",
        {"auth_errors_24h": errors},
        finding=errors > 0,
    )


@tool("Roaming prices for a country. plan: forfait_2e, serie_free or free_5g.")
def roaming_tariff(ctx: ToolContext, country: str, plan: str = "") -> ToolResult:
    plan = plan or _plan_key(ctx.subscriber.offer)
    db = sqlite3.connect(f"file:{ctx.index_db.as_posix()}?mode=ro", uri=True)
    rows = db.execute("SELECT country, tariffs FROM roaming WHERE plan = ?", (plan,)).fetchall()
    db.close()
    # The DB writes "Etats-Unis"; the LLM may write "États-Unis": compare without accents.
    match = [r for r in rows if _fold(r[0]) == _fold(country)]
    if not match:
        raise ToolError(f"pas de tarif pour '{country}' ({plan})")
    name, tariffs = match[0]
    return ToolResult(f"Tarifs depuis {name} ({plan})", {"tariffs": tariffs})


def _fold(text: str) -> str:
    """Lowercase, no accents, no surrounding spaces: 'États-Unis ' -> 'etats-unis'."""
    decomposed = unicodedata.normalize("NFD", text.strip().lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _plan_key(offer: str) -> str:
    if "2" in offer and "€" in offer:
        return "forfait_2e"
    return "serie_free" if "Série" in offer else "free_5g"


# ---------------------------------------------------------------- billing


@tool("Direct debit status: mandate, last debit, rejection reason, amount due.")
def payment_status(ctx: ToolContext, fields: list[str] | None = None) -> ToolResult:
    b = ctx.subscriber.billing
    rejected = b.last_debit_result == "rejected"
    return ToolResult(
        f"Dernier prélèvement : {'REJETÉ' if rejected else 'OK'}"
        + (f" ({b.rejection_reason}), {b.outstanding_eur:.2f} € dus" if rejected else "")
        + f", mandat {b.mandate_status}",
        b.model_dump(),
        finding=rejected,
    )


@tool("Subscriber portal freshness: replication lag, cache age.")
def portal_cache_check(ctx: ToolContext, checks: list[str] | None = None) -> ToolResult:
    lag = ctx.subscriber.billing.portal_lag_minutes
    lagging = lag > PORTAL_LAG_ALERT_MIN
    return ToolResult(
        f"Retard de synchronisation du portail : {lag} min" + (" -> décalage" if lagging else ""),
        {"replication_lag_min": lag},
        finding=lagging,
    )


@tool("Expected service reactivation delay after payment.")
def reactivation_eta(
    ctx: ToolContext, after_payment_minutes_range: list[int] | None = None
) -> ToolResult:
    low, high = after_payment_minutes_range or (15, 240)
    unpaid = ctx.subscriber.billing.suspension_reason == "unpaid"
    return ToolResult(
        f"Réactivation automatique {low} min à {high // 60} h après paiement"
        + (" (suspension pour impayé)" if unpaid else ""),
        {"min_minutes": low, "max_minutes": high},
        finding=unpaid,
    )


@tool("Account checks: IBAN format, mandate signature, identity, address.")
def account_validation(ctx: ToolContext, checks: list[str] | None = None) -> ToolResult:
    b = ctx.subscriber.billing
    problems = [
        p
        for p, bad in (
            ("mandat expiré", b.mandate_status != "active"),
            ("IBAN invalide", not b.iban_valid),
        )
        if bad
    ]
    return ToolResult(
        "Anomalies : " + ", ".join(problems)
        if problems
        else "Compte valide (IBAN, mandat, identité)",
        {"problems": problems},
        finding=bool(problems),
    )


# ---------------------------------------------------------------- actions (side effects)


@tool("Open a support ticket.", side_effect=True)
def open_ticket(
    ctx: ToolContext, category: str = "support", priority: str = "normal"
) -> ToolResult:
    ticket = {
        "id": f"TCK-{1001 + len(ctx.tickets)}",
        "subscriber": ctx.subscriber.id,
        "category": category,
        "priority": priority,
        "created": ctx.now.isoformat(timespec="minutes"),
    }
    ctx.tickets.append(ticket)
    return ToolResult(f"Ticket {ticket['id']} ouvert ({category}, priorité {priority})", ticket)


@tool("Book a technician visit on the first available slot.", side_effect=True)
def schedule_technician(ctx: ToolContext, reason: str = "intervention") -> ToolResult:
    day = ctx.now + timedelta(days=2)
    while day.weekday() >= 5:  # no visits on weekends
        day += timedelta(days=1)
    slot = f"{day:%d/%m/%Y} 08:00-12:00"
    appointment = {
        "id": f"RDV-{501 + len(ctx.appointments)}",
        "subscriber": ctx.subscriber.id,
        "slot": slot,
        "reason": reason,
    }
    ctx.appointments.append(appointment)
    return ToolResult(
        f"RDV technicien {appointment['id']} le {slot}. {APPOINTMENT_POLICY}", appointment
    )
