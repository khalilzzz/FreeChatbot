# End-to-end scenario evaluation

Scripted advisor calls (eval/scenarios.jsonl) played against each model. Counts are passed/total checks. Latency is measured on the LLM server used for the run.

| Model | Scenarios fully passed | Dev | Held-out test | Hard | Routing | Yes/no extraction | Conclusion | KB gold retrieved | Citations valid | Decision p50 / max (ms) | First token p50 (ms) | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mistral-small | 83/100 | 15/15 | 32/35 | 36/50 | 103/110 | 87/89 | 36/38 | 20/33 | 27/33 | 1531 / 2280 | 944 | 0 |

Note (added by hand): shipped setup, Mistral-Small-3.2-24B AWQ on one uncapped RTX 3090 with vLLM 0.34: 2-turn history outside a diagnosis, yes/no labels on every tree node (added after manual testing), no reranker. Earlier setups (routing rule, reranker, history everywhere, Qwen3-8B on the first 50 scenarios) are compared in ABSTRACT.md.

## Failed checks: mistral-small (2026-12-09 23:54)

- `t_kb_wifi_key` grounding: « comment il change la clé wifi de sa box ? » -> cited=[]
- `t_kb_bills` retrieval: « où il peut retrouver ses factures freebox ? » -> retrieved=['art.1171', 'art.285', 'art.931', 'Trouver son identifiant Freebox', 'RT386']
- `t_kb_tv` route: « écran noir sur la télé, pas de signal du player » -> card=Ligne fixe / Freebox: baisse de débit + micro-coupures intermittentes · question 1
- `t_kb_tv` retrieval: « écran noir sur la télé, pas de signal du player » -> retrieved=[]
- `t_kb_tv` grounding: « écran noir sur la télé, pas de signal du player » -> cited=[]
- `h_x_technician_saw` extract: « le technicien passé la semaine dernière a relevé des pics d'erreurs » -> answer=unknown
- `h_x_technician_saw` outcome: « c'est mieux depuis qu'il a débranché le CPL du salon » -> outcome=None pending=[]
- `h_x_not_enough_money` extract: « rien d'anormal sur le dossier, il n'avait juste pas assez sur son compte » -> answer=no
- `h_x_not_enough_money` outcome: « rien d'anormal sur le dossier, il n'avait juste pas assez sur son compte » -> outcome=bill_outcome_account_anomaly pending=[]
- `h_kb_stolen_phone` route: « il s'est fait voler son portable dans le métro, il faut couper sa ligne » -> card=Action à confirmer
- `h_kb_stolen_phone` retrieval: « il s'est fait voler son portable dans le métro, il faut couper sa ligne » -> retrieved=[]
- `h_kb_stolen_phone` grounding: « il s'est fait voler son portable dans le métro, il faut couper sa ligne » -> cited=[]
- `h_kb_leaving_box` retrieval: « il part chez SFR, il doit rendre la box ? » -> retrieved=['art.1004', 'art.1615', 'art.1613', 'RT009', 'RT194']
- `h_kb_keep_landline` retrieval: « il veut garder son numéro de fixe en partant chez un autre opérateur » -> retrieved=['art.885', 'art.1131', 'art.582', 'RT39', 'RT44']
- `h_kb_harassing_number` retrieval: « un numéro inconnu l'appelle 10 fois par jour, comment l'empêcher ? » -> retrieved=['art.1908', 'art.894', 'art.892', 'RT331', 'RT182']
- `h_kb_parcel_sms` retrieval: « elle a reçu un SMS qui lui demande de payer des frais de livraison, c'est normal ? » -> retrieved=['art.1683', 'art.893', 'art.950', "Explication d'une surconsommation roamin", 'Détail de règles de dédommagement']
- `h_kb_laptop_via_phone` retrieval: « il voudrait connecter son ordinateur à internet avec son portable » -> retrieved=['art.1543', 'art.1009', 'art.352', 'RT238', 'RT97']
- `h_kb_landline_to_mobile` route: « quand il n'est pas chez lui, il voudrait recevoir les appels du fixe sur son portable » -> card=Mobile: appels qui coupent + data instable (4G/5G) selon lieux · question 1
- `h_kb_landline_to_mobile` retrieval: « quand il n'est pas chez lui, il voudrait recevoir les appels du fixe sur son portable » -> retrieved=[]
- `h_kb_landline_to_mobile` grounding: « quand il n'est pas chez lui, il voudrait recevoir les appels du fixe sur son portable » -> cited=[]
- `h_kb_tv_squares` route: « l'image de la télé se fige et fait des carrés » -> card=Ligne fixe / Freebox: baisse de débit + micro-coupures intermittentes · question 1
- `h_kb_tv_squares` retrieval: « l'image de la télé se fige et fait des carrés » -> retrieved=[]
- `h_kb_tv_squares` grounding: « l'image de la télé se fige et fait des carrés » -> cited=[]
- `h_follow_wifi_app` retrieval: « et s'il veut le faire depuis son téléphone ? » -> retrieved=['art.1051', 'art.1769', 'art.1462', 'RT328', 'RT404']
- `h_follow_mobile_bills` route: « comment il voit ses factures ? » -> card=Compte: prélèvement rejeté + service partiellement suspendu + incohérences espace abonné · question 1
- `h_follow_mobile_bills` retrieval: « comment il voit ses factures ? » -> retrieved=[]
- `h_follow_mobile_bills` grounding: « comment il voit ses factures ? » -> cited=[]
- `h_follow_mobile_bills` retrieval: « et pour son forfait mobile ? » -> retrieved=['art.919', 'art.949', 'art.887', 'RT394', 'RT395']
- `h_tool_london` route: « il va à Londres pour le boulot, il paiera combien ? » -> card=Outil · roaming_tariff system=roaming_tariff : pas de tarif pour 'Royaume-Uni' (serie_free)
- `h_tool_report_outage` route: « signale l'incident, sa ligne est HS depuis 3 jours » -> card=Ligne fixe / Freebox: baisse de débit + micro-coupures intermittentes · question 1 system=Ligne instable sur 120 min : 14 désynchros, CRC 38/min, variation SNR 5.0 dB 7 j
