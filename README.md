# llm-zipper

Compression de texte **sans perte** en français à l'aide des probabilités prédites par un modèle de langage (LLM) et d'un **codage arithmétique 32-bit**, accompagnée d'un compresseur parallèle par **codage de Huffman** (`huffman-zipper`) basé sur les fréquences des caractères en français.

---

## Comment ça marche ?

Les compresseurs classiques (`gzip`, `lzma`) repèrent surtout des répétitions exactes de suites d'octets. Un modèle de langage autorégressif exploite la grammaire, le vocabulaire et le contexte pour prédire la probabilité $P(\text{token}_i \mid \text{contexte})$ du token suivant :

- Plus le token réel est prévisible par le modèle, plus sa probabilité est élevée, et moins le codeur arithmétique consomme de bits (environ $-\log_2 P$ bits par token).
- À la décompression, le même modèle rejoue exactement la même prédiction pas à pas à partir des tokens déjà décodés : on retrouve le texte original **octet pour octet**, même pour les fins de ligne Windows (`CRLF`).

```mermaid
flowchart LR
    A["Texte UTF-8"] --> B["Tokenizer + gestion CRLF"]
    B --> C["LLM causal (KV-cache + fenêtre glissante)"]
    C -->|"P(token | contexte)"| D["Codage arithmétique 32-bit"]
    D --> E["Archive .lzip (en-tête 6 à 7 octets)"]
```

---

## Résultats mesurés

Sur le texte français d'exemple ([data/samples/exemple_fr.txt](data/samples/exemple_fr.txt), `1 580` octets UTF-8) avec un petit modèle tournant entièrement sur CPU (`asi/gpt-fr-cased-small`, 124M paramètres) :

![Comparaison des taux de compression sur un texte français](docs/benchmark_fr.png)

| Méthode | Taille finale | Ratio | Gain | Vérification |
| :--- | ---: | ---: | ---: | :--- |
| Brut (UTF-8) | 1 580 o | 1.000x | 0.0% | Référence |
| Huffman (dynamique) | 997 o | 0.631x | 36.9% | Sans perte |
| `lzma (-9)` | 968 o | 0.613x | 38.7% | Sans perte |
| Huffman (table française) | 864 o | 0.547x | 45.3% | Sans perte |
| `gzip (-9)` | 859 o | 0.544x | 45.6% | Sans perte |
| **LLM-Zipper (`asi/gpt-fr-cased-small`)** | **243 o** | **0.154x** | **84.6%** | **Sans perte (en-tête 6 o)** |

> **Remarque sur les performances CPU** : sur un PC portable standard sans GPU, `asi/gpt-fr-cased-small` tourne à ~20–25 tokens/s. C'est idéal pour des textes courts/moyens ou des expériences ; un livre complet (~135 000 tokens) demande ~1h30–2h sur CPU, alors que `huffman-zipper` reste quasi instantané (< 1 s).

---

## Installation (`venv` + `pip`)

> Prérequis : Python 3.10+. Aucun GPU requis.

### 1. Créer et activer l'environnement virtuel

**Windows (PowerShell) :**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**Linux / macOS :**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 2. Installer les dépendances

**Pour utiliser la compression par LLM sur CPU** (installe PyTorch en version CPU légère au lieu de CUDA) :

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[hf]"
```

**Pour utiliser uniquement `huffman-zipper` (zéro dépendance externe) :**

```powershell
pip install -e .
```

---

## Comment tester sur un texte

Tu peux utiliser directement les commandes `llm-zipper` / `huffman-zipper` (ou `python -m llm_zipper` / `python -m llm_zipper.huffman_cli`).

### 1. Compression et vérification par LLM (`.lzip`)

```powershell
# Compresser un texte (barre de progression + ETA en direct)
llm-zipper compress data/samples/exemple_fr.txt -o exemple.lzip --model asi/gpt-fr-cased-small

# Inspecter l'en-tête binaire sans charger le modèle
llm-zipper inspect exemple.lzip

# Décompresser le fichier
llm-zipper decompress exemple.lzip -o exemple_restaure.txt

# Vérifier en une commande que l'archive se décompresse exactement vers l'original (SHA-256)
llm-zipper verify exemple.lzip data/samples/exemple_fr.txt

# Comparer UTF-8, Huffman (français/dynamique), gzip, lzma et LLM-Zipper
llm-zipper benchmark data/samples/exemple_fr.txt --model asi/gpt-fr-cased-small
```

### 2. Compression parallèle par Huffman (`.huff`)

```powershell
# Afficher les caractères français triés par fréquence et leur code binaire
huffman-zipper table --top 20

# Compresser avec la table statistique française (ou --mode dynamic)
huffman-zipper compress data/samples/exemple_fr.txt -o exemple.huff

# Décompresser et vérifier octet pour octet
huffman-zipper decompress exemple.huff -o exemple_huff.txt
huffman-zipper verify exemple.huff data/samples/exemple_fr.txt
```

---

## Comment changer de modèle

Il suffit de passer n'importe quel identifiant de modèle causal compatible `AutoModelForCausalLM` sur Hugging Face via `--model <identifiant>` :

```powershell
llm-zipper compress mon_texte.txt -o mon_texte.lzip --model Qwen/Qwen2.5-0.5B
```

L'identifiant du modèle est enregistré dans l'en-tête du fichier `.lzip`, donc la décompression (`decompress` et `verify`) recharge automatiquement le bon modèle sans avoir besoin de le repréciser.

### Modèles gratuits recommandés (CPU)

| Modèle | Paramètres | Taille disque approx. | Usage conseillé |
| :--- | :--- | :--- | :--- |
| `asi/gpt-fr-cased-small` | ~124 M | ~500 Mo | **Défaut** : rapide sur CPU, spécialisé français, excellent compromis vitesse/taux. |
| `Qwen/Qwen2.5-0.5B` | ~500 M | ~1 Go | Plus lent sur CPU, mais contexte plus grand et taux de compression souvent supérieur. |
| `HuggingFaceTB/SmolLM2-135M` | ~135 M | ~270 Mo | Ultra-léger (orienté anglais), pratique pour tester l'exécution rapide. |
| `mock` | — | 0 Mo | Modèle factice déterministe intégré pour tester la chaîne hors-ligne sans PyTorch. |

### Options utiles sur les longs textes

- `--window N --overlap M` : règle la taille de la fenêtre glissante et le recouvrement en tokens (par défaut `window = max_context_length` du modèle, `overlap = window // 2`).
- `--checksum` : ajoute 4 octets `CRC32` dans l'en-tête `.lzip` pour contrôler l'intégrité à la décompression (omis par défaut pour minimiser la taille).
- `--local-only` : utilise uniquement le cache Hugging Face déjà présent sur le disque (sans requête réseau).
- `-q` / `--quiet` : masque la barre de progression.

---

## Format `.lzip` et livres entiers

- **En-tête minimaliste (6 à 7 octets)** : signature `b"LZ"` (2 o) + octet drapeaux/version (dont le bit `FLAG_CRLF` pour restaurer les `\r\n` Windows sans surcoût) + code modèle (1 octet pour les modèles connus, chaîne UTF-8 sinon) + nombre de tokens en varint ULEB128.
- **Livres entiers en mémoire constante** : lorsque le texte dépasse la fenêtre du modèle (`1024` tokens sur `asi/gpt-fr-cased-small`), le moteur libère l'ancien KV-cache et réamorce proprement sur le recouvrement configuré. Compression et décompression exécutent strictement la même séquence `prefill` / `step` pour éviter toute dérive flottante.

---

## Arborescence du projet

```text
llm-zipper/
├── README.md                              # Documentation et guide d'utilisation
├── pyproject.toml                         # Configuration du package et points d'entrée CLI
├── .gitignore
├── docs/
│   └── benchmark_fr.png                   # Graphique comparatif des taux de compression
├── data/
│   └── samples/
│       └── exemple_fr.txt                 # Texte d'exemple en français
├── src/
│   └── llm_zipper/
│       ├── __init__.py
│       ├── __main__.py                    # Exécution `python -m llm_zipper`
│       ├── cli.py                         # CLI principale (compress, decompress, inspect, verify, benchmark)
│       ├── engine.py                      # Moteur à fenêtre glissante + vérification SHA-256
│       ├── huffman_cli.py                 # CLI parallèle Huffman pour le français
│       ├── coder/
│       │   ├── arithmetic.py              # Codage arithmétique 32-bit en streaming
│       │   └── huffman.py                 # Codage de Huffman canonique (français & dynamique)
│       ├── models/
│       │   ├── base.py                    # Interface LanguageModelBackend
│       │   ├── mock.py                    # Modèle factice déterministe hors-ligne
│       │   └── transformers_backend.py    # Backend CPU Hugging Face avec KV-cache
│       └── archive/
│           └── format.py                  # Sérialisation binaire compacte .lzip v1
└── tests/                                 # Suite de tests unitaires hors-ligne (`unittest` / `pytest`)
```

---

## Sources et articles scientifiques

- **Article court résumant l'approche implémentée ici** :  
  Chandra Shekhara Kaushik Valmeekam, Krishna Narayanan, Dileep Kalathil, Jean-Francois Chamberland & Srinivas Shakkottai (2023), *LLMZip: Lossless Text Compression using Large Language Models* — https://arxiv.org/abs/2306.04050  
  *(Décrit directement le couplage d'un LLM causal prédisant les distributions du prochain token avec le codage arithmétique sur fenêtre glissante.)*
- **Référence théorique complémentaire** :  
  Grégoire Delétang, Anian Ruoss, Paul-Ambroise Duquenne, Elliot Catt, Tim Genewein, Christopher Mattern, Jordi Grau-Moya, Li Kevin Wenliang, Matthew Aitchison, Laurent Orseau, Marcus Hutter & Joel Veness (Google DeepMind, ICLR 2024), *Language Modeling Is Compression* — https://arxiv.org/abs/2309.10668
