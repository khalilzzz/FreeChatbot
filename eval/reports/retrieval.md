# Retrieval evaluation

33 hand-written queries: 10 exact-token, 23 paraphrase; 17 articles, 16 standard responses.

| Configuration | R@1 | R@5 | MRR@10 | R@5 exact | R@5 paraphrase | ms/query |
|---|---|---|---|---|---|---|
| BM25 | 0.55 | 0.67 | 0.61 | 0.90 | 0.57 | 3 |
| Dense (e5-small) | 0.58 | 0.82 | 0.67 | 0.90 | 0.78 | 10 |
| Hybrid (RRF) | 0.55 | 0.76 | 0.63 | 1.00 | 0.65 | 12 |
| Hybrid + tag boost | 0.61 | 0.76 | 0.67 | 1.00 | 0.65 | 12 |
| Hybrid + tag boost + rerank | 0.67 | 0.82 | 0.72 | 0.90 | 0.78 | 1134 |

The rerank row was measured on a school workstation CPU with `RERANK_MODEL=BAAI/bge-reranker-v2-m3-int8`; the other rows on a laptop CPU.

## Queries not ranked first by 'Hybrid + tag boost'

- `afficheur 88:88 la box s'allume pas` -> gold rank 3 (Boîtier ADSL bloqué sur 88:88)
- `le wifi capte mal dans la chambre` -> gold rank >10 (Améliorer mon Wi-Fi (Delta variant) or app guide)
- `part en vacances aux états-unis, internet inclus dans son forfait ?` -> gold rank 10 (Destinations incluses / tarifs à l'étranger)
- `la télé indique que la connexion est trop lente` -> gold rank >10 (Mon téléviseur affiche Erreur de débit)
- `payer une facture freebox en retard` -> gold rank 3 (Régulariser une facture Freebox impayée)
- `pas de 5G alors que le téléphone est compatible` -> gold rank 2 (Je ne capte pas la 5G avec mon téléphone compatible)
- `il déménage, comment transférer la freebox` -> gold rank 2 (Comment déménager mon abonnement Freebox)
- `internet rame le soir en fibre` -> gold rank >10 (RT138 Débit faible en fibre)
- `la box perd la connexion et redémarre toute seule` -> gold rank >10 (RT242 Pertes de synchro ou reboot en boucle)
- `l'abonné devient très agressif au téléphone` -> gold rank >10 (RT211 Abonné insultant)
- `les boîtiers CPL ne sont pas reconnus par le server` -> gold rank >10 (RT114 Freeplug server non détecté)
- `sa boîte mail est pleine, il ne reçoit plus rien` -> gold rank 3 (RT380 Email en overquota)
- `internet du portable très lent en voyage hors de France` -> gold rank >10 (RT131 Lenteurs internet Free Mobile (à l'étranger))
