# Mon IA Locale

Un assistant IA qui tourne **entièrement sur votre ordinateur** et ne répond qu'à partir de **sources que vous maîtrisez** : fichiers texte, Markdown et archives ZIM (documentation hors ligne). Pas de cloud, pas d'API payante, pas de réponses sorties de nulle part.

Projet né d'un workshop d'expérimentation des outils IA, pour accompagner l'apprentissage de logiciels de création avec des données transparentes.

## Ce que ça fait

- **Répond uniquement à partir de vos sources** et cite chaque information avec un numéro [n]. Si l'information n'y est pas, l'IA doit le dire.
- **Lit vos textes** (`.txt`, `.md`, `.markdown`) placés dans le dossier `textes/`.
- **Interroge des archives ZIM** (par exemple des wikis ou de la documentation au format Kiwix) placées dans `zims/`, même volumineuses.
- **Comprend les questions de suivi** (« et lui ? ») grâce à la mémoire des derniers échanges.
- **Cherche mieux** : reformulation de la question, questions voisines (synonymes, autre angle), classement mêlant mots-clés et sens (embeddings), puis lecture détaillée des passages retenus.
- **Se personnalise** : un prompt système libre (ton, rôle, niveau de détail) dans l'onglet *Configuration*.
- **S'enrichit** : l'onglet *Ajouter un retour d'expérience* enregistre une astuce dans `textes/`, prise en compte immédiatement.
- **Se contrôle** : on coche ou décoche les sources utilisées dans l'onglet *Sources*.

## Comment ça marche

```
Question
   ↓ reformulation + questions complémentaires + mots-clés (dans la langue des ZIM)
   ↓ recherche dans vos textes (embeddings) et dans les archives ZIM
   ↓ découpage en sections, classement (mots-clés + sens)
   ↓ lecture passage par passage par le modèle
   ↓ rédaction de la réponse avec références [n]
```

| Brique | Rôle |
|---|---|
| [Ollama](https://ollama.com) + `llama3.1` | génération des réponses |
| `nomic-embed-text` | recherche par le sens |
| [libzim](https://github.com/openzim/python-libzim) | lecture des archives ZIM |
| [Gradio](https://www.gradio.app) | interface web |

## Installation (Windows)

Prérequis : **[Ollama](https://ollama.com/download)** installé. Le reste est automatique.

1. Téléchargez le projet et décompressez-le.
2. Double-cliquez sur **`lancer.bat`**.

Au premier lancement, le script :

- cherche Python 3.10 ou plus, et propose de l'installer (3.12, sans droits administrateur) s'il est absent ;
- crée un environnement virtuel `.venv` et installe les dépendances ;
- démarre Ollama et télécharge les modèles `llama3.1` et `nomic-embed-text` (plusieurs Go, prévoyez de la place et un peu de patience) ;
- télécharge les polices Poppins et Inter ;
- ouvre l'application dans votre navigateur.

Les lancements suivants sont immédiats.

### Ajouter vos sources

- Déposez vos fichiers `.txt` / `.md` dans **`textes/`**.
- Déposez vos archives `.zim` dans **`zims/`** (bibliothèque : [library.kiwix.org](https://library.kiwix.org)).

### Désinstaller

Lancez **`desinstaller.bat`** : il supprime `.venv` et `polices/`, et propose (au choix) de retirer les modèles Ollama et Python 3.12. Vos dossiers `textes/` et `zims/` ne sont jamais touchés.

## Réglages

Les paramètres sont regroupés en haut de `chatbot_web.py` : modèle utilisé, nombre de pages et de sections envoyées au modèle, poids du sens dans le classement, lecture détaillée activable ou non, affichage des mots-clés sous les réponses, etc. Chaque réglage est commenté.

## Confidentialité

- Le modèle tourne en local via Ollama ; vos sources ne quittent pas votre machine.
- La télémétrie de Gradio est désactivée.
- ⚠️ **Par défaut, l'application crée un lien public temporaire** (`share=True`) affiché en bas de la page. Toute personne disposant de ce lien peut utiliser l'IA et interroger vos sources tant que le programme tourne. Pour un usage strictement local, remplacez `demo.launch(share=True, inbrowser=True)` par `demo.launch(inbrowser=True)` à la fin de `chatbot_web.py`.

## Limites connues

- Script de lancement pour Windows uniquement (sur macOS/Linux : `pip install -r requirements.txt`, `ollama pull llama3.1`, `ollama pull nomic-embed-text`, puis `python chatbot_web.py`).
- La qualité des réponses dépend du modèle local et de la qualité de vos sources.
- Les réponses sont plus lentes qu'avec un service en ligne, surtout avec la lecture détaillée des passages.

## Crédits

Développé par Rafaël Fèvres, Altiné Gueye et Aylan Hadjam, étudiants en L3 Design à l'université Bordeaux Montaigne, dans le cadre d'un workshop d'expérimentation des outils IA.

## Licences

- **Documentation** : les documents sur lesquels s'appuie l'assistant (textes et archives ZIM) sont placés sous licence **Creative Commons**. Si vous réutilisez ou redistribuez ces contenus, respectez les conditions de la variante qui s'applique à chacun (attribution, partage dans les mêmes conditions, usage non commercial, etc.), indiquée par leur source.
- **Code** : *à compléter* (par exemple MIT).
- **Composants tiers** : les polices Poppins et Inter sont sous licence SIL OFL ; les modèles `llama3.1` et `nomic-embed-text` ont leurs propres licences (Llama 3.1 : licence Meta). Gradio, Ollama, libzim et numpy conservent leurs licences respectives.
