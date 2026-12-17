import os
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"  # aucune donnée envoyée

from datetime import date
from pathlib import Path
import math
import re
import time
import html
import unicodedata
import base64
import inspect
import numpy as np
import ollama
import gradio as gr
from libzim.reader import Archive
from libzim.search import Query, Searcher
from libzim.suggestion import SuggestionSearcher

MODELE = "llama3.1"
MODELE_EMBED = "nomic-embed-text"
DOSSIER = Path(__file__).parent

LANGUE_ZIM = "auto"           # langue des pages du ZIM : "auto" (lue dans les archives), "anglais" ou "français"
TRADUIRE_QUESTION = True      # extrait des mots-clés dans la langue du ZIM (un appel de plus au modèle)
AFFICHER_CONTEXTE = False     # True : affiche dans le terminal le texte envoyé au modèle
DEBUG_DANS_LE_CHAT = True     # True : affiche les mots-clés sous chaque réponse
SEUIL_TEXTES = 0.55           # pertinence minimale d'un de vos textes (entre 0 et 1)
NB_PAGES = 6                  # nombre maximum de pages d'un ZIM dont des passages sont envoyés au modèle
NB_SECTIONS = 12               # nombre maximum de sections (passages) envoyées au modèle, par ZIM
MAX_SECTIONS_PAR_PAGE = 5     # au plus N sections de la même page (laisse la place à d'autres pages)
NB_CANDIDATES = 30            # résultats demandés à chaque recherche dans le ZIM (niveau 1)
MAX_PAGES_LUES = 30           # pages réellement lues et découpées en sections (niveau 2)
NB_FINALISTES = 40            # sections départagées par le modèle d'embeddings (niveau 4)
TAILLE_SECTION = 200          # taille maximale d'une section, en mots
BUDGET_CARACTERES = 14000      # texte maximal envoyé au modèle par ZIM
NB_PAGES_LIEES = 4            # pour les N meilleures pages, lit aussi leurs sous-pages (ex : Dracaufeu/Génération 8)
MAX_SOUS_PAGES = 20           # nombre maximum de sous-pages ajoutées
SEUIL_RELATIF = 0.35           # une section est écartée si elle vaut moins de 35 % de la meilleure
NB_TOURS_MEMOIRE = 3          # derniers échanges utilisés pour comprendre une question de suivi ("il", "elle"...)
UTILISER_EMBEDDINGS_ZIM = True  # True : le sens de la question départage les sections (nomic-embed-text)
NB_SOUS_QUESTIONS = 2         # questions voisines cherchées en plus (synonymes, autre angle) ; 0 pour désactiver
EXTRACTION_PAR_PASSAGE = True # True : le modèle lit les passages un par un et note tout ce qui répond (plus lent, rien n'est oublié)
EXTRACTION_REPLI = True       # True : si la lecture passage par passage ne retient rien, le texte brut est quand même envoyé au modèle
TAILLE_PAQUET = 3500          # caractères lus à la fois par le modèle en mode extraction
POIDS_SEMANTIQUE = 0.5        # part du sens dans le classement final (0 = mots-clés seuls, 1 = sens seul)
SIM_PLANCHER = 0.40           # similarité (cosinus) en dessous de laquelle une section n'a aucun point « sens »
SIM_EXCELLENTE = 0.75         # similarité à partir de laquelle une section a tous les points « sens »
POIDS_EXPRESSIONS = 0.5       # bonus quand les mots de la question apparaissent côte à côte (« lance flammes » = « Lance-Flammes »)
EXTENSIONS_TEXTES = {".txt", ".md", ".markdown"}   # types de fichiers lus dans le dossier "textes"

# mots à ignorer pour la recherche (sans accents)
MOTS_VIDES = {
    "quelles", "quelle", "quels", "quel", "peux", "peut", "peuvent", "trouver", "trouve",
    "dans", "avec", "pour", "comment", "quoi", "quand", "sont", "etre", "avoir", "faire",
    "cette", "cela", "dont", "vous", "nous", "elle", "mais", "donc", "plus", "tout", "tous",
    "tres", "aussi", "fait", "veux", "voudrais", "savoir", "dire", "aller", "les", "des",
    "est", "une", "que", "qui", "sur", "par", "pas", "aux", "ces", "ses", "mes", "son",
    "the", "and", "how", "can", "you", "for", "with", "what", "does", "are", "use", "from",
    "this", "that", "into", "about", "which", "where", "have", "your", "keyword", "keywords",
    "jeux", "jeu", "video", "videos",   # trop présents partout pour aider à chercher
}

(DOSSIER / "textes").mkdir(exist_ok=True)
(DOSSIER / "zims").mkdir(exist_ok=True)
(DOSSIER / "polices").mkdir(exist_ok=True)


# ---------- 1. Vos textes ----------

def decouper(texte, taille=150):
    mots = texte.split()
    return [" ".join(mots[i:i + taille]) for i in range(0, len(mots), taille)]


def vecteurs(textes, prefixe, lot=16):
    """Calcule les embeddings par petits lots (évite de saturer le moteur d'Ollama)."""
    resultat = []
    for i in range(0, len(textes), lot):
        reponse = ollama.embed(model=MODELE_EMBED,
                               input=[prefixe + t for t in textes[i:i + lot]])
        resultat += reponse["embeddings"]
    return resultat


morceaux = []
embs = None


def markdown_vers_texte(md):
    """Allège un fichier markdown : retire l'en-tête YAML, le code HTML et la syntaxe (liens, titres, gras...)."""
    md = re.sub(r"\A---\s*\n.*?\n---\s*\n", "", md, flags=re.S)        # en-tête YAML (front matter)
    md = re.sub(r"(?s)<!--.*?-->", " ", md)                                # commentaires HTML
    md = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", md)                    # images -> texte alternatif
    md = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", md)                     # liens -> texte du lien
    md = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", md)                          # marques de titres
    md = re.sub(r"(?m)^\s*([-*_]\s*){3,}$", " ", md)                        # lignes de séparation
    md = re.sub(r"(?m)^\s{0,3}>\s?", "", md)                               # citations
    md = re.sub(r"(?m)^(\s*)([-*+]|\d+[.)])\s+", r"\1", md)                # puces et numéros
    md = re.sub(r"(\*\*|__|~~|`{1,3})", "", md)                            # gras, barré, code
    md = md.replace("|", " ")                                              # séparateurs de tableaux
    return re.sub(r"[ \t]+", " ", md)


def lire_fichier_texte(fichier):
    texte = fichier.read_text(encoding="utf-8-sig", errors="replace")
    if fichier.suffix.lower() in {".md", ".markdown"}:
        texte = markdown_vers_texte(texte)
    return texte


def charger_textes():
    """Lit tous les .txt, .md et .markdown du dossier 'textes' et calcule leurs embeddings."""
    global morceaux, embs
    nouveaux = []
    fichiers = [f for f in (DOSSIER / "textes").iterdir()
                if f.is_file() and f.suffix.lower() in EXTENSIONS_TEXTES]
    for fichier in sorted(fichiers):
        for m in decouper(lire_fichier_texte(fichier)):
            nouveaux.append({"source": fichier.name, "texte": m})
    nouveaux_embs = None
    if nouveaux:
        nouveaux_embs = np.array(vecteurs([m["texte"] for m in nouveaux], "search_document: "))
    morceaux, embs = nouveaux, nouveaux_embs


def chercher_textes(question, k=3, actifs=None):
    """actifs : noms des fichiers autorisés (None = tous)."""
    if embs is None or not morceaux:
        return []
    q = np.array(vecteurs([question], "search_query: ")[0])
    scores = embs @ q / (np.linalg.norm(embs, axis=1) * np.linalg.norm(q))
    if actifs is not None:
        autorises = np.array([m["source"] in actifs for m in morceaux])
        if not autorises.any():
            return []
        scores = np.where(autorises, scores, -1.0)
    meilleurs = np.argsort(scores)[::-1][:k]
    print("[Pertinence de vos textes :",
          ", ".join(f"{morceaux[i]['source']} {scores[i]:.2f}" for i in meilleurs), "]")
    return [dict(morceaux[i], score=float(scores[i])) for i in meilleurs if scores[i] >= SEUIL_TEXTES]


# ---------- 2. Les fichiers ZIM ----------

def html_vers_texte(h):
    """Extrait le texte utile d'une page web (sans menus, en-têtes ni pieds de page)."""
    def nettoyer(x):
        x = re.sub(r"(?is)<(script|style|nav|header|footer|aside|noscript|svg|form)\b.*?</\1>", " ", x)
        x = re.sub(r"<[^>]+>", " ", x)
        return re.sub(r"\s+", " ", html.unescape(x)).strip()

    principal = re.search(r"(?is)<(main|article)\b.*?</\1>", h)
    if principal:
        texte = nettoyer(principal.group(0))
        if len(texte) > 300:
            return texte
    return nettoyer(h)


def sans_accents(texte):
    return "".join(c for c in unicodedata.normalize("NFD", texte)
                   if unicodedata.category(c) != "Mn")


def normaliser(texte):
    return sans_accents(texte).lower()


def mots_cles(texte):
    return [m for m in re.findall(r"\w+", texte)
            if len(m) >= 3 and normaliser(m) not in MOTS_VIDES]


def _plat(texte):
    """Texte sans accents ni majuscules, où traits d'union et apostrophes deviennent des espaces
    (« Lance-Flammes » et « lance flammes » deviennent identiques)."""
    return re.sub(r"\s+", " ", re.sub(r"[-'’_]", " ", normaliser(texte))).strip()


def expressions(texte):
    """Groupes de mots à retrouver côte à côte : mots composés (Lance-Flammes), suites de mots à majuscule
    (Affinity Photo) et paires de mots-clés voisins (« lance flammes » écrit sans trait d'union)."""
    trouvees = []
    for m in re.findall(r"\w+(?:-\w+)+", texte):
        parties = m.split("-")
        if all(len(x) >= 3 and normaliser(x) not in MOTS_VIDES for x in parties):
            trouvees.append(" ".join(parties))
    for m in re.findall(r"[A-ZÀ-ÖØ-Þ]\w+(?:\s+[A-ZÀ-ÖØ-Þ]\w+)+", texte):
        mots = m.split()
        while mots and (len(mots[0]) < 3 or normaliser(mots[0]) in MOTS_VIDES):
            mots.pop(0)
        if len(mots) >= 2:
            trouvees.append(" ".join(mots))
    cles = mots_cles(texte)
    trouvees += [f"{a} {b}" for a, b in zip(cles, cles[1:])]
    uniques, vus = [], set()
    for e in trouvees:
        e = e.lower()
        if len(e) >= 5 and _plat(e) not in vus:
            vus.add(_plat(e))
            uniques.append(e)
    return uniques[:8]


def langue_effective():
    """Langue des archives ZIM : réglage manuel, ou lue dans les métadonnées des archives (auto)."""
    if LANGUE_ZIM != "auto":
        return LANGUE_ZIM
    codes = set()
    for z in (DOSSIER / "zims").glob("*.zim"):
        try:
            codes |= {c.strip().lower() for c in bytes(ouvrir_zim(z).get_metadata("Language")).decode().split(",")}
        except Exception:
            pass
    return "français" if codes and all(c.startswith("fr") for c in codes) else "anglais"


def termes_de_recherche(question):
    """Mots-clés pour interroger le ZIM. Vos propres mots passent toujours en premier ;
    le modèle ne sert qu'à les compléter (traduction) quand les archives sont dans une autre langue."""
    termes = mots_cles(question)
    langue = langue_effective()
    if TRADUIRE_QUESTION and normaliser(langue) != "francais":
        try:
            r = ollama.chat(model=MODELE, messages=[
                {"role": "system", "content": (
                    f"Tu extrais des mots-clés de recherche. Réponds uniquement par une liste de "
                    f"3 à 6 mots-clés en {langue}, séparés par des virgules, sans aucune phrase. "
                    "Ne remplace jamais un nom propre (personne, lieu, produit, marque, logiciel, champ) "
                    "par un autre mot : garde-le tel quel.")},
                {"role": "user", "content": question},
            ], options={"temperature": 0})
            termes += mots_cles(r["message"]["content"])
        except Exception as erreur:
            print("[Extraction des mots-clés impossible :", erreur, "]")
    uniques, vus = [], set()
    for t in termes:
        n = normaliser(t)
        if n not in vus:
            vus.add(n)
            uniques.append(t)
    return uniques[:10]


def html_vers_sections(h, titre_page):
    """Découpe une page web en sections selon ses titres (h1 à h6).
    Chaque section garde son fil d'Ariane (Page > Titre > Sous-titre) : l'information est hiérarchisée."""
    h = re.sub(r"(?is)<(script|style|nav|header|footer|aside|noscript|svg|form)\b.*?</\1>", " ", h)
    principal = re.search(r"(?is)<(main|article)\b.*?</\1>", h)
    if principal and len(re.sub(r"<[^>]+>", "", principal.group(0))) > 300:
        h = principal.group(0)

    def texte_de(x):
        x = re.sub(r"(?i)</t[dh]\s*>", " | ", x)                  # cellules de tableau séparées par « | »
        x = re.sub(r"(?i)</(tr|li)\s*>|<br\s*/?>", " ; ", x)      # lignes de tableau et puces séparées par « ; »
        return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", x))).strip()

    sections, pile, en_attente = [], [], ""
    fil_courant = [titre_page]

    def ajouter(fil, texte):
        mots = texte.split()
        for i in range(0, len(mots), TAILLE_SECTION):
            sections.append({"fil": fil, "texte": " ".join(mots[i:i + TAILLE_SECTION]), "pos": len(sections)})

    def ajouter_ou_reporter(fil, titre, corps):
        """Une section trop courte est rattachée à la suivante au lieu de rester isolée."""
        nonlocal en_attente
        suite = (titre + ". " if titre else "") + corps
        texte = (en_attente + " " + suite).strip() if en_attente else corps
        if len(texte.split()) < 30:
            en_attente = (en_attente + " " + suite).strip()
        else:
            en_attente = ""
            ajouter(fil, texte)

    morceaux_html = re.split(r"(?is)<h([1-6])\b[^>]*>(.*?)</h\1>", h)
    ajouter_ou_reporter(fil_courant, "", texte_de(morceaux_html[0]))
    titre_page_norm = normaliser(titre_page)
    for i in range(1, len(morceaux_html) - 2, 3):
        niveau, titre, corps = int(morceaux_html[i]), texte_de(morceaux_html[i + 1]), texte_de(morceaux_html[i + 2])
        if not titre:
            continue
        while pile and pile[-1][0] >= niveau:
            pile.pop()
        pile.append((niveau, titre))
        fil_courant = [titre_page] + [t for _, t in pile if normaliser(t) != titre_page_norm]
        ajouter_ou_reporter(fil_courant, titre, corps)
    if en_attente:
        if sections:
            sections[-1]["texte"] += " " + en_attente
        elif len(en_attente) >= 200:
            ajouter(fil_courant, en_attente)
    return sections


_ZIMS_OUVERTS = {}      # archives déjà ouvertes (évite de les rouvrir à chaque question)
_PAGES_PAR_TERME = {}   # nombre de pages contenant chaque terme, par archive


def ouvrir_zim(chemin_zim):
    cle = (str(chemin_zim), Path(chemin_zim).stat().st_mtime)
    if cle not in _ZIMS_OUVERTS:
        _ZIMS_OUVERTS[cle] = Archive(str(chemin_zim))
    return _ZIMS_OUVERTS[cle]


def chercher_zim(chemin_zim, termes, question="", k=NB_PAGES):
    """Recherche hiérarchisée, dont le coût ne dépend pas de la taille de l'archive :
    1. candidats : plusieurs recherches (texte intégral + titres), fusionnées par rang ;
    2. lecture des seules MAX_PAGES_LUES meilleures pages, découpées par titres en sections ;
    3. classement des sections par mots-clés (mots rares favorisés, titres favorisés) ;
    4. départage des meilleures sections par le sens (embeddings) ;
    5. sélection variée : quelques pages, quelques sections par page, remises dans l'ordre de lecture."""
    if not termes:
        return []
    zim = ouvrir_zim(chemin_zim)
    chercheur = Searcher(zim)
    suggereur = SuggestionSearcher(zim)
    nom = Path(chemin_zim).name

    def lancer(requete):
        try:
            return chercheur.search(Query().set_query(requete))
        except Exception:        # archive sans index de texte intégral, ou requête refusée
            return None

    def par_texte(requete, n):
        res = lancer(requete)
        if not res:
            return []
        try:
            return [getattr(r, "path", r) for r in res.get_results(0, min(n, res.get_estimated_matches()))]
        except Exception:
            return []

    def par_titre(requete, n=8):
        try:
            s = suggereur.suggest(requete)
            return [getattr(r, "path", r) for r in s.get_results(0, min(n, s.get_estimated_matches()))]
        except Exception:
            return []

    def nb_pages(t):
        cle = (str(chemin_zim), normaliser(t))
        if cle not in _PAGES_PAR_TERME:
            total = 0
            for v in dict.fromkeys([t, sans_accents(t)]):
                res = lancer(v)
                if res:
                    total = max(total, res.get_estimated_matches())
            _PAGES_PAR_TERME[cle] = total
        return _PAGES_PAR_TERME[cle]

    # poids des mots : un mot présent dans peu de pages est plus informatif (idf)
    total_pages = getattr(zim, "article_count", 0) or getattr(zim, "entry_count", 0) or 100000
    nb = {t: min(nb_pages(t), total_pages) for t in termes}
    utiles = [t for t in termes if nb[t] > 0] or list(termes)
    rares = sorted(utiles, key=lambda t: nb[t])
    cibles = []
    for t in utiles:
        n = normaliser(t)
        radical = n[:max(5, len(n) - 2)] if len(n) > 5 else n          # racine : évolue / évolution, niveau / niveaux
        cibles.append((radical, math.log(1 + (total_pages - nb[t] + 0.5) / (nb[t] + 0.5))))

    # --- niveau 1 : pages candidates (fusion des classements, sans rien lire) ---
    # expressions à retrouver côte à côte ; seules celles faites de mots rares servent à chercher des pages
    expr = list(dict.fromkeys(expressions(question) + expressions(" ".join(termes))))
    mots_rares = {normaliser(t) for t in rares[:4]}
    expr_requete = [e for e in expr if all(normaliser(w) in mots_rares for w in _plat(e).split())][:2]
    requetes = list(dict.fromkeys([" ".join(utiles[:6]), " ".join(rares[:3]), " ".join(rares[:2])]))
    listes = [(par_texte(r, NB_CANDIDATES), 1.0) for r in requetes]
    listes += [(par_texte('"' + e + '"', NB_CANDIDATES), 1.5) for e in expr_requete]
    listes += [(par_texte(t, NB_CANDIDATES // 2), 0.5) for t in rares[:4]]
    requetes_titre = list(dict.fromkeys(expr_requete + [" ".join(rares[:2])] + rares[:3]))
    listes += [(par_titre(r), 1.5) for r in requetes_titre]
    avant = {}
    for chemins, poids in listes:
        for rang, chemin in enumerate(chemins):
            avant[chemin] = avant.get(chemin, 0) + poids / (60 + rang)
    if not avant:
        return []
    ordre = sorted(avant, key=avant.get, reverse=True)[:MAX_PAGES_LUES]
    meilleur_avant = avant[ordre[0]]

    # --- niveau 1 bis : sous-pages des meilleures pages (ex : Dracaufeu -> Dracaufeu/Génération 8) ---
    liees = []
    for chemin in ordre[:NB_PAGES_LIEES]:
        try:
            entree = zim.get_entry_by_path(chemin)
            if entree.is_redirect:
                entree = entree.get_redirect_entry()
            titre, base = entree.title, entree.path
        except Exception:
            continue
        for sous in par_titre(titre + "/", 40):
            if sous.startswith(base + "/") and sous not in avant and sous not in liees:
                liees.append(sous)
    for sous in liees[:MAX_SOUS_PAGES]:
        avant[sous] = 0.5 * meilleur_avant
        ordre.append(sous)

    # --- niveau 2 : lecture des pages retenues, découpées en sections ---
    sections, pages_lues = [], set()
    for chemin in ordre:
        try:
            entree = zim.get_entry_by_path(chemin)
            if entree.is_redirect:
                entree = entree.get_redirect_entry()
            if entree.path in pages_lues:
                continue
            pages_lues.add(entree.path)
            item = entree.get_item()
            if not item.mimetype.startswith("text/html"):
                continue
            contenu = bytes(item.content).decode("utf-8", errors="ignore")
        except Exception:
            continue
        for sec in html_vers_sections(contenu, entree.title):
            sec.update(page=entree.title, chemin=entree.path, prior=avant[chemin] / meilleur_avant)
            sections.append(sec)
    if not sections:
        return []

    # --- niveau 3 : classement des sections par mots-clés (type BM25) ---
    # mots comptés au début de mot seulement (« lance » ne compte pas dans « balancer »), expressions côte à côte
    # favorisées, et une section qui ne contient qu'un mot de la question (le sujet seul) est fortement pénalisée
    moyenne = sum(len(sec["texte"].split()) for sec in sections) / len(sections)
    k1, b = 1.2, 0.75
    # une page « Titre (précision) » est une variante de la page « Titre » : elle passe après la page principale
    # sauf si la question parle de cette précision (ex : « Dracaufeu (Expedition 39) » pour une question sur les cartes)
    titres_lus = {normaliser(sec["page"]) for sec in sections}
    mots_question = {normaliser(t) for t in termes} | set(_plat(question).split())
    facteurs_titres = {}

    def facteur_variante(titre):
        if titre not in facteurs_titres:
            m = re.match(r"^(.*?)\s*\(([^)]*)\)\s*$", titre)
            facteurs_titres[titre] = 1.0
            if m and normaliser(m.group(1)) in titres_lus and not (set(_plat(m.group(2)).split()) & mots_question):
                facteurs_titres[titre] = 0.3
        return facteurs_titres[titre]

    motifs = [re.compile(r"\b" + re.escape(radical)) for radical, _ in cibles]
    poids_total = sum(p for _, p in cibles) or 1.0
    poids_expr = 2 * POIDS_EXPRESSIONS * poids_total / len(cibles)
    for sec in sections:
        texte_norm = normaliser(sec["texte"])
        titre_norm = normaliser(sec["page"])
        rubriques_norm = normaliser(" ".join(sec["fil"][1:]))
        plat_texte, plat_fil = " " + _plat(sec["texte"]), " " + _plat(" ".join(sec["fil"]))
        n_mots = len(sec["texte"].split())
        score, poids_trouves = 0.0, 0.0
        for (radical, poids), motif in zip(cibles, motifs):
            tf = len(motif.findall(texte_norm))
            dans_titre = bool(motif.search(titre_norm))
            dans_rubrique = bool(motif.search(rubriques_norm))
            if tf:
                score += poids * tf * (k1 + 1) / (tf + k1 * (1 - b + b * n_mots / moyenne))
            if dans_titre:
                score += poids
            if dans_rubrique:
                score += 2 * poids
            if tf or dans_titre or dans_rubrique:
                poids_trouves += poids
        for e in expr:
            motif_expr = " " + _plat(e)
            if motif_expr in plat_fil:
                score += 2 * poids_expr
            elif motif_expr in plat_texte:
                score += poids_expr
        couverture = poids_trouves / poids_total          # part (pondérée par la rareté) des mots de la question présents
        sec["kw"] = score * (0.2 + 0.8 * couverture ** 2) * facteur_variante(sec["page"])
    maxi = max(sec["kw"] for sec in sections) or 1.0
    for sec in sections:
        sec["score"] = 0.8 * sec["kw"] / maxi + 0.2 * sec["prior"]
    sections.sort(key=lambda sec: sec["score"], reverse=True)

    # --- niveau 4 : le sens de la question départage les meilleures sections ---
    if UTILISER_EMBEDDINGS_ZIM and question:
        finalistes = sections[:NB_FINALISTES]
        try:
            q = np.array(vecteurs([f"{question} ({' '.join(termes)})"], "search_query: ")[0])
            d = np.array(vecteurs([" > ".join(sec["fil"]) + " : " + sec["texte"] for sec in finalistes],
                                  "search_document: "))
            sim = d @ q / (np.linalg.norm(d, axis=1) * np.linalg.norm(q))
            # similarité absolue : si aucune section n'est vraiment proche, aucune n'est artificiellement promue
            sim = np.clip((sim - SIM_PLANCHER) / (SIM_EXCELLENTE - SIM_PLANCHER), 0.0, 1.0)
            for sec, v in zip(finalistes, sim):
                sec["score"] = (1 - POIDS_SEMANTIQUE) * sec["score"] + POIDS_SEMANTIQUE * float(v)
            finalistes.sort(key=lambda sec: sec["score"], reverse=True)
            sections = finalistes
        except Exception as erreur:
            print("[Classement par le sens impossible, mots-clés seuls :", erreur, "]")

    # --- niveau 5 : sélection variée, présentée dans l'ordre de lecture ---
    choisies, par_page, caracteres = [], {}, 0
    meilleure_note = sections[0]["score"]
    for sec in sections:
        if len(choisies) >= NB_SECTIONS:
            break
        if choisies and sec["score"] < SEUIL_RELATIF * meilleure_note:
            break     # les suivantes sont encore moins pertinentes
        if sec["chemin"] not in par_page and len(par_page) >= k:
            continue
        if par_page.get(sec["chemin"], 0) >= MAX_SECTIONS_PAR_PAGE:
            continue
        if choisies and caracteres + len(sec["texte"]) > BUDGET_CARACTERES:
            continue
        choisies.append(sec)
        par_page[sec["chemin"]] = par_page.get(sec["chemin"], 0) + 1
        caracteres += len(sec["texte"])

    pages = {}
    for sec in choisies:
        pages.setdefault(sec["chemin"], []).append(sec)
    extraits = []
    for secs in pages.values():
        secs.sort(key=lambda sec: sec["pos"])
        blocs = [(f"[{' > '.join(sec['fil'])}]\n" if len(sec["fil"]) > 1 else "") + sec["texte"] for sec in secs]
        extraits.append({"source": f"{nom} / {secs[0]['page']}", "texte": "\n\n".join(blocs)})
    print(f"[ZIM {nom} : {len(pages_lues)} pages lues, {len(sections)} sections, "
          f"{len(choisies)} retenues dans {len(extraits)} page(s)]")
    return extraits


# ---------- 3. Le chat ----------

# Types de sources reconnus (indiqués au modèle devant chaque extrait du contexte)
EXTENSIONS_BASES = {".csv", ".tsv", ".json", ".jsonl", ".db", ".sqlite", ".sqlite3", ".xlsx"}


def type_source(source):
    """Devine le type d'une source d'après son nom : base de données, site web (archive ZIM) ou texte."""
    fichier = source.split(" / ")[0]
    extension = Path(fichier).suffix.lower()
    if extension in EXTENSIONS_BASES:
        return "base de données"                    # enregistrements, lignes, champs
    if extension == ".zim":
        return "site web / encyclopédie"            # page d'une archive ZIM (« archive.zim / Titre de la page »)
    return "texte"                                  # fichier .txt / .md


CONSIGNE = (
    "Tu es un assistant de recherche d'information. Tu réponds à la question en t'appuyant uniquement sur le "
    "CONTEXTE fourni, quel que soit son type. Chaque extrait est numéroté [n] et indique le type de sa source : "
    "« base de données » (enregistrements, lignes, champs, colonnes), « site web / encyclopédie » (pages, sections) "
    "ou « texte » (document, notes, article). Adapte ta lecture au type : "
    "dans une base de données, repère l'enregistrement ou les lignes qui correspondent à la question, lis la "
    "valeur du bon champ (colonne) et recopie les chiffres, dates, identifiants et unités exactement ; "
    "dans un site web ou une encyclopédie, tiens compte du titre de la page et de la section, qui disent de quoi "
    "parle l'extrait ; dans un texte, retrouve le passage qui répond et reste fidèle à son sens. "
    "Réponds dans la langue de la question (français par défaut) ; si le contexte est dans une autre langue, "
    "traduis-le. Lis tout le contexte avant de répondre et commence directement par la réponse, sans reformuler "
    "la question. "
    "FORMAT, toujours le même : "
    "1) une première phrase courte et simple qui répond directement à la question, sans jargon ; "
    "2) puis, si le contexte contient des détails, une liste à puces : une puce par élément distinct "
    "(enregistrement, valeur, cas, version, étape, argument...), avec les valeurs précises, "
    "chaque puce finissant par sa référence [n] ; "
    "3) si une information demandée manque dans le contexte, une dernière phrase qui dit précisément laquelle. "
    "Phrases courtes, vocabulaire courant, pas de titres. Pour comparer plusieurs enregistrements ou lister "
    "plusieurs valeurs de mêmes champs, une liste à puces claire suffit. "
    "Réponds à ce que l'utilisateur veut réellement savoir, même si la question est implicite, elliptique "
    "ou négative (« ça ne peut pas… ? » demande en fait si c'est possible et comment). "
    "Sois complet sur ce qui répond à la question (tous les enregistrements, cas, versions ou arguments "
    "concernés), pas seulement le premier trouvé, mais n'ajoute rien qui n'y réponde pas : "
    "ignore les extraits qui parlent d'un autre sujet ou d'un autre cadre que celui demandé "
    "(autre version, autre période, autre catégorie, autre produit, adaptation). "
    "Si la question précise un cadre (une date, une version, un lieu, un support, une catégorie), "
    "n'utilise que les extraits de ce cadre. "
    "Ne confonds pas des notions voisines (une personne, un lieu ou un objet proche n'est pas celui de la question) ; "
    "privilégie les extraits dont le titre ou le champ correspond exactement à ce qui est demandé. "
    "Ne réponds jamais « non » ou « aucun résultat » sans avoir vérifié tout le contexte. "
    "Si le contexte ne contient qu'une partie de la réponse, donne cette partie et dis précisément ce qui manque, "
    "sans te contredire. "
    "N'invente rien et ne fais aucune supposition : si le contexte ne répond pas précisément à la "
    "question posée, dis-le plutôt que de répondre à côté. "
    "N'écris jamais « on peut supposer » ni « il est probable » : affirme ce que dit le contexte, ou dis qu'il ne le dit pas. "
    "Après chaque information, indique le numéro de la source dont elle vient, seulement sous la forme [1] ou [2] "
    "en fin de phrase : ne recopie jamais les titres de pages, de sections ou de colonnes entre crochets, "
    "ni le nom des fichiers. Ne cite pas les sources qui ne servent pas à ta réponse. "
    "Donne les valeurs précises que le contexte contient (nombres, dates, noms, versions, étapes) au lieu de rester général. "
    "Quand les sources se contredisent ou diffèrent selon la version ou la date, dis-le et indique laquelle "
    "s'applique à chacune. "
    "Les extraits sur un cas particulier (un exemple isolé, une personne, un exemplaire) ne servent que si la "
    "question porte précisément sur ce cas ; ne les mélange pas à la règle générale. "
    "Si la question porte sur un logiciel, garde entre parenthèses les noms de menus, d'outils et de boutons "
    "tels qu'ils apparaissent dans le logiciel, et donne des étapes claires pour une procédure."
)


def choix_textes():
    """Un choix par fichier du dossier « textes »."""
    return sorted(f.name for f in (DOSSIER / "textes").iterdir()
                  if f.is_file() and f.suffix.lower() in EXTENSIONS_TEXTES)


def choix_zims():
    """Un choix par archive du dossier « zims »."""
    return sorted(z.name for z in (DOSSIER / "zims").glob("*.zim"))


def rafraichir_cases(actuel, connus):
    """Met la liste des textes à jour : les nouveaux fichiers (ex : retours d'expérience) apparaissent cochés,
    les cases déjà décochées par l'utilisateur le restent."""
    choix = choix_textes()
    nouveaux = [n for n in choix if n not in (connus or [])]
    valeur = [v for v in (actuel or []) if v in choix] + nouveaux
    return gr.update(choices=choix, value=valeur), choix


FICHIER_CONFIG = DOSSIER / "configuration.txt"   # prompt système écrit par les utilisateurs (onglet « Configuration »)
TAILLE_MAX_CONFIG = 4000                          # caractères maximum


def lire_prompt_utilisateur():
    try:
        return FICHIER_CONFIG.read_text(encoding="utf-8-sig").strip()
    except OSError:
        return ""


def consigne_complete():
    """Consigne de base, suivie des consignes écrites par les utilisateurs dans l'onglet « Configuration »."""
    perso = lire_prompt_utilisateur()
    if not perso:
        return CONSIGNE
    return (CONSIGNE + "\n\nCONSIGNES SUPPLÉMENTAIRES DE L'UTILISATEUR (style, ton, format, rôle...). "
            "Applique-les à la façon de répondre, mais continue à t'appuyer uniquement sur le CONTEXTE "
            "et n'invente jamais d'information absente du contexte :\n" + perso)


# Pastilles de statut à gauche des réponses (façon Claude Code) ; les couleurs sont définies dans le CSS
PASTILLES = {
    "recherche": "Recherche dans les sources",
    "redaction": "Rédaction de la réponse",
    "termine": "Réponse terminée",
    "erreur": "Erreur",
}


def ligne_debug(texte):
    """Ligne d'information sous une réponse (mots-clés...), affichée en gris par le CSS."""
    return '\n\n<span class="debug-chat">' + html.escape(texte, quote=False) + "</span>"


def pastille(etat):
    """Petit point coloré placé en début de message ; le CSS le déplace à gauche du texte."""
    return f'<span class="pastille pastille-{etat}" title="{PASTILLES[etat]}"></span>'


def texte_brut(contenu):
    """Texte d'un message de l'historique, sans pastille HTML ni pied de page (sources, mots-clés)."""
    if isinstance(contenu, (list, tuple)):
        contenu = " ".join(texte_brut(c) for c in contenu)
    elif isinstance(contenu, dict):
        contenu = contenu.get("text") or contenu.get("content") or ""
    contenu = re.split(r"\n\s*>\s*\*\*Sources|Mots-clés de recherche :|⏱", str(contenu or ""))[0]
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", contenu)).strip()


def tours_precedents(historique, n=NB_TOURS_MEMOIRE):
    """Derniers messages, quel que soit le format de l'historique (paires ou dictionnaires)."""
    tours = []
    for h in historique or []:
        if isinstance(h, dict):
            tours.append((h.get("role"), texte_brut(h.get("content"))))
        elif isinstance(h, (list, tuple)) and len(h) == 2:
            tours += [("user", texte_brut(h[0])), ("assistant", texte_brut(h[1]))]
    return [(r, t) for r, t in tours if t][-2 * n:]


def _radicaux(texte):
    """Mots d'un texte sans accents ni pluriel (pour comparer « flammes » et « flamme »)."""
    return {re.sub(r"[sx]$", "", normaliser(m)) for m in re.findall(r"\w+", texte)}


def garde_les_termes(original, reformulee):
    """True si tous les mots importants de la question d'origine se retrouvent tels quels dans la reformulation
    (empêche par exemple « lance flammes » de devenir « lancer des flammes »)."""
    presents = _radicaux(reformulee)
    return all(re.sub(r"[sx]$", "", normaliser(m)) in presents for m in mots_cles(original))


EXEMPLES_REFORMULATION = (
    "EXEMPLES :\n"
    "CONVERSATION : Utilisateur : comment Dracaufeu apprend-il Lance-Flammes ?\n"
    "DERNIÈRE QUESTION : à quel niveau ?\n"
    "REFORMULATION : À quel niveau Dracaufeu apprend-il Lance-Flammes par montée de niveau ?\n\n"
    "CONVERSATION : Utilisateur : comment Dracaufeu apprend-il Lance-Flammes ?\n"
    "DERNIÈRE QUESTION : il ne peut pas l'apprendre par montée de niveau ?\n"
    "REFORMULATION : Dracaufeu peut-il apprendre Lance-Flammes par montée de niveau, et à quel niveau ?\n\n"
    "CONVERSATION : Utilisateur : où trouver l'outil Plume dans Affinity Photo ?\n"
    "DERNIÈRE QUESTION : et dans Designer ?\n"
    "REFORMULATION : Où trouver l'outil Plume dans Affinity Designer ?\n\n"
    "CONVERSATION : Utilisateur : où trouver l'outil Plume dans Affinity Photo ?\n"
    "DERNIÈRE QUESTION : quelle est la capitale du Japon ?\n"
    "REFORMULATION : Quelle est la capitale du Japon ?"
)


def question_autonome(question, historique):
    """Réécrit une question de suivi (« à quel niveau ? », « il ne peut pas ? ») en vraie question complète."""
    tours = tours_precedents(historique)
    if not tours:
        return question
    # les questions de l'utilisateur en entier ; les réponses de l'assistant en court (elles peuvent être fausses)
    conversation = "\n".join(
        f"Utilisateur : {t[:400]}" if r == "user" else f"Assistant : {t[:200]}" for r, t in tours)
    try:
        r = ollama.chat(model=MODELE, messages=[
            {"role": "system", "content": (
                "Tu reformules la DERNIÈRE question d'une conversation pour qu'elle se comprenne seule. "
                "La reformulation est TOUJOURS une question complète (jamais une affirmation) qui demande "
                "la même chose que la dernière question. Si la question est courte ou elliptique "
                "(« à quel niveau ? », « et pour X ? », « pourquoi ? »), reprends le sujet et le verbe de l'échange "
                "précédent. Si elle est négative (« il ne peut pas… ? »), reformule-la en question positive. "
                "Remplace « il », « elle », « l' », « ça » par les noms exacts. "
                "Garde tels quels tous les autres mots de la question (noms de capacités, d'outils, de logiciels, "
                "de personnages...) : ne les remplace pas par des synonymes et ne change pas leur forme. Si la question change de sujet, "
                "recopie-la. Réponds uniquement par la question reformulée, en français, sur une seule ligne.\n\n"
                + EXEMPLES_REFORMULATION)},
            {"role": "user", "content": f"CONVERSATION :\n{conversation}\n\nDERNIÈRE QUESTION : {question}\nREFORMULATION :"},
        ], options={"temperature": 0})
        lignes = r["message"]["content"].strip().splitlines()
        nouvelle = lignes[0].strip().strip('"«» ') if lignes else ""
        nouvelle = re.sub(r"(?i)^reformulation\s*:\s*", "", nouvelle)
        if 3 <= len(nouvelle) <= 400 and nouvelle.endswith("?") and garde_les_termes(question, nouvelle):
            return nouvelle
        # reformulation inutilisable (affirmation...) : on colle la question courte à la précédente
        precedente = next((t for role, t in reversed(tours) if role == "user"), "")
        if precedente and len(question.split()) <= 8:
            return f"{precedente} {question}".strip()
    except Exception as erreur:
        print("[Reformulation de la question impossible :", erreur, "]")
    return question


def sous_questions(question, n=NB_SOUS_QUESTIONS):
    """Questions voisines (synonymes, autre angle) pour ne pas s'arrêter aux premiers résultats."""
    if n <= 0:
        return []
    try:
        r = ollama.chat(model=MODELE, messages=[
            {"role": "system", "content": (
                f"Tu aides un moteur de recherche. À partir de la question, écris {n} autres questions, "
                "une par ligne, qui cherchent la même information sous un autre angle. Chaque question doit garder "
                "tels quels TOUS les mots importants de la question d'origine (noms propres, noms de capacités, "
                "d'outils, de logiciels) et y ajouter seulement un mot ou une expression voisine. N'invente rien. "
                "Exemples :\n"
                "« Comment Dracaufeu apprend-il Lance-Flammes ? » -> « Dracaufeu apprend Lance-Flammes par montée de "
                "niveau ? » | « Dracaufeu apprend Lance-Flammes par CT, reproduction ou tuteur ? »\n"
                "« Où est l'outil Plume dans Affinity Photo ? » -> « Où est l'outil Plume dans la barre d'outils "
                "d'Affinity Photo ? » | « Quel est le raccourci clavier de l'outil Plume dans Affinity Photo ? »\n"
                "Réponds uniquement par les questions, une par ligne, sans numéro ni commentaire.")},
            {"role": "user", "content": question},
        ], options={"temperature": 0})
        resultat = []
        for ligne in r["message"]["content"].splitlines():
            ligne = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", ligne).strip(' "«»')
            if (10 <= len(ligne) <= 300 and normaliser(ligne) != normaliser(question)
                    and garde_les_termes(question, ligne)):
                resultat.append(ligne)
        return resultat[:n]
    except Exception as erreur:
        print("[Questions complémentaires impossibles :", erreur, "]")
        return []


def fusionner_contextes(liste):
    """Regroupe par source les extraits des différentes recherches, sans doublons."""
    par_source, vus = {}, set()
    for c in liste:
        blocs = par_source.setdefault(c["source"], [])
        for bloc in c["texte"].split("\n\n"):
            cle = normaliser(bloc)[:200]
            if bloc.strip() and cle not in vus:
                vus.add(cle)
                blocs.append(bloc)
    return [{"source": s, "texte": "\n\n".join(b)} for s, b in par_source.items() if b]


def paquets_de_contexte(contexte, taille=TAILLE_PAQUET):
    """Découpe le contexte en paquets (source, texte) que le modèle peut lire un par un."""
    paquets = []
    for c in contexte:
        courant = ""
        for bloc in c["texte"].split("\n\n"):
            if courant and len(courant) + len(bloc) > taille:
                paquets.append((c["source"], courant))
                courant = ""
            courant += ("\n\n" if courant else "") + bloc
        if courant:
            paquets.append((c["source"], courant))
    return paquets


def extraire_paquet(question, texte):
    """Le modèle lit UN paquet et en note tout ce qui répond à la question (« » si rien)."""
    r = ollama.chat(model=MODELE, messages=[
        {"role": "system", "content": (
            "Tu lis un PASSAGE et tu en extrais uniquement ce qui répond directement à la QUESTION. "
            "Chaque bloc du passage peut être précédé du titre de sa page et de sa section entre crochets : "
            "ce titre dit de quoi il parle, tiens-en compte. Retiens chaque fait, valeur, date, étape, condition "
            "ou exception qui répond à la question, avec la version, la période ou le contexte auquel il s'applique. "
            "Écris une ligne par fait, sous la forme « [titre] sujet : fait précis avec ses valeurs ». "
            "Dans un grand tableau ou une longue liste, ne garde que les lignes qui concernent le sujet de la question, "
            "avec les valeurs de leurs colonnes (champ, nombre, date, version). Recopie fidèlement les chiffres et les noms. "
            "Le passage peut employer d'autres mots que la question (synonymes, équivalent dans une autre langue : « workshop » = « atelier », « classe » = « groupe », « promotion ») et présenter l'information en tableau "
            "(cellules séparées par « | », lignes par « ; ») ou en liste : repère aussi ces lignes. "
            "IGNORE ce qui parle d'un autre sujet que celui de la question, même s'il partage un mot avec elle, "
            "et ce qui relève d'un autre cadre que celui demandé (autre support, autre version, autre période, "
            "adaptation, produit dérivé). N'ajoute rien qui ne soit pas dans le passage et ne devine pas. "
            "Si le passage ne contient rien qui réponde, réponds exactement : RIEN")},
        {"role": "user", "content": f"QUESTION : {question}\n\nPASSAGE :\n{texte}"},
    ], options={"temperature": 0, "num_ctx": 8192})
    t = r["message"]["content"].strip()
    return "" if not t or t.upper().startswith("RIEN") else t


def rogner_contexte(contexte, limite=12000):
    """Garde le début de chaque source jusqu'à une taille maximale (évite de saturer le modèle en cas de repli)."""
    if not contexte:
        return contexte
    part = max(1500, limite // len(contexte))
    return [{"source": c["source"], "texte": c["texte"][:part]} for c in contexte]


def duree(secondes):
    """12,4 s  ou  1 min 05 s."""
    if secondes < 60:
        return f"{secondes:.1f}".replace(".", ",") + " s"
    return f"{int(secondes // 60)} min {int(secondes % 60):02d} s"


def champ(morceau, nom):
    """Lit un champ d'un morceau de réponse Ollama (objet ou dictionnaire)."""
    valeur = morceau.get(nom) if isinstance(morceau, dict) else getattr(morceau, nom, None)
    return valeur if isinstance(valeur, (int, float)) else None


def stats_ia(debut, tokens=None, t_premier=None, tokens_prompt=None):
    """Petite ligne grise : temps écoulé, tokens générés (en direct), vitesse, tokens du contexte une fois fini."""
    maintenant = time.time()
    morceaux = [f"⏱ {duree(maintenant - debut)}"]
    if tokens is not None:
        morceaux.append(f"{tokens} tokens")
        if t_premier and tokens > 1 and maintenant - t_premier > 0.5:
            morceaux.append(f"{tokens / (maintenant - t_premier):.1f}".replace(".", ",") + " tok/s")
    if tokens_prompt:
        morceaux.append(f"contexte : {tokens_prompt} tokens")
    return '<span class="stats-ia">' + " · ".join(morceaux) + "</span>"


def discuter(question, historique, textes_actifs=None, zims_actifs=None):
    debut = time.time()
    try:
        textes_ok = choix_textes() if textes_actifs is None else list(textes_actifs)
        zims_ok = choix_zims() if zims_actifs is None else list(zims_actifs)
        if not (set(textes_ok) & set(choix_textes()) or set(zims_ok) & set(choix_zims())):
            yield (pastille("termine") + "Aucune source n'est cochée. Cochez au moins une source "
                   "dans l'onglet « Sources » pour que l'IA puisse répondre.")
            return
        yield pastille("recherche") + "Recherche dans les sources..." + "\n\n" + stats_ia(debut)
        question_seule = question_autonome(question, historique)
        complementaires = sous_questions(question_seule)
        variantes = [question_seule] + complementaires
        termes, trouves = [], []
        for i, v in enumerate(variantes, 1):
            yield pastille("recherche") + f"Lecture des pages trouvées ({i}/{len(variantes)})..." + "\n\n" + stats_ia(debut)
            t = termes_de_recherche(v)
            if i == 1:
                termes = t
            trouves += chercher_textes(v, actifs=textes_ok)
            for z in sorted((DOSSIER / "zims").glob("*.zim")):
                if z.name in zims_ok:
                    trouves += chercher_zim(z, t, v)
        demande = question_seule if question_seule == question else (
            f"{question_seule}\n(question telle que l'utilisateur l'a écrite : {question})")
        contexte = fusionner_contextes(trouves)
        if EXTRACTION_PAR_PASSAGE and contexte:
            paquets = paquets_de_contexte(contexte)
            notes = []
            for n, (source, texte) in enumerate(paquets, 1):
                yield pastille("recherche") + f"Lecture détaillée des passages ({n}/{len(paquets)})..." + "\n\n" + stats_ia(debut)
                try:
                    faits = extraire_paquet(demande, texte)
                except Exception as erreur:
                    print("[Extraction impossible :", erreur, "]")
                    faits = texte
                print(f"[Lecture {n}/{len(paquets)} : {source} -> "
                      f"{str(len(faits)) + ' caractères retenus' if faits else 'rien'}]")
                if faits:
                    notes.append({"source": source, "texte": faits})
            if notes:
                contexte = fusionner_contextes(notes)
            elif EXTRACTION_REPLI:
                print("[Aucun passage retenu par la lecture détaillée : repli sur le texte brut des sources]")
                contexte = rogner_contexte(contexte)
            else:
                consultees = ", ".join(dict.fromkeys(c["source"] for c in contexte))
                pied = "\n\n> **Pages consultées :** " + consultees.replace("\n", " ")
                if DEBUG_DANS_LE_CHAT:
                    pied += ligne_debug("Mots-clés de recherche : " + (", ".join(termes) or "aucun"))
                yield (pastille("termine") + "Aucun passage des sources ne répond précisément à cette question. "
                       "Essayez avec d'autres mots, ou avec le nom exact de la page ou de la fonction cherchée." + pied)
                return
        blocs = "\n\n".join(f"[{i}] SOURCE ({type_source(c['source'])}) : {c['source']}\n{c['texte']}"
                            for i, c in enumerate(contexte, 1))
        if AFFICHER_CONTEXTE:
            print("\n----- CONTEXTE ENVOYÉ AU MODÈLE -----\n" + blocs + "\n--------------------------------------\n")
        messages = [
            {"role": "system", "content": consigne_complete()},
            {"role": "user", "content": f"CONTEXTE :\n{blocs}\n\nQUESTION : {demande}\n\nRéponds selon le FORMAT demandé, avec les références [n]."},
        ]
        yield pastille("redaction") + "Rédaction de la réponse..." + "\n\n" + stats_ia(debut)
        reponse = ""
        tokens = 0                  # un morceau reçu en streaming ≈ un token ; remplacé par le compte exact à la fin
        t_premier = None
        tokens_exacts = tokens_prompt = None
        for p in ollama.chat(model=MODELE, messages=messages, stream=True,
                             options={"num_ctx": 16384, "temperature": 0.1}):
            if t_premier is None:
                t_premier = time.time()
            reponse += p["message"]["content"]
            tokens += 1
            tokens_exacts = champ(p, "eval_count") or tokens_exacts
            tokens_prompt = champ(p, "prompt_eval_count") or tokens_prompt
            yield pastille("redaction") + reponse + "\n\n" + stats_ia(debut, tokens, t_premier)
        if tokens_exacts:
            tokens = int(tokens_exacts)
        ligne_stats = stats_ia(debut, tokens, t_premier, int(tokens_prompt) if tokens_prompt else None)
        sources = ", ".join(f"[{i}] {c['source']}" for i, c in enumerate(contexte, 1)) or "aucune"
        pied = "\n\n> **Sources :** " + sources.replace("\n", " ")   # citation : affichée en blanc par le CSS
        if DEBUG_DANS_LE_CHAT:
            if question_seule != question:
                pied += ligne_debug("Question comprise : " + question_seule)
            if complementaires:
                pied += ligne_debug("Questions complémentaires : " + " | ".join(complementaires))
            pied += ligne_debug("Mots-clés de recherche : " + (", ".join(termes) or "aucun"))
        yield pastille("termine") + reponse + "\n\n" + ligne_stats + pied
    except Exception as erreur:
        yield pastille("erreur") + f"Erreur : {erreur}"


# ---------- 4. Ajout d'un retour d'expérience ----------

def enregistrer_retour(logiciel, titre, auteur, texte):
    if not (logiciel.strip() and titre.strip() and texte.strip()):
        return "Le logiciel, le titre et le texte sont obligatoires."
    slug = re.sub(r"[^a-z0-9]+", "-", normaliser(titre)).strip("-") or "retour"
    chemin = DOSSIER / "textes" / f"retour_{date.today()}_{slug}.txt"
    if chemin.exists():
        chemin = chemin.with_name(f"retour_{date.today()}_{slug}_{int(time.time())}.txt")
    contenu = (f"Logiciel : {logiciel.strip()}\nTitre : {titre.strip()}\n"
               f"Auteur : {auteur.strip() or 'anonyme'}\nDate : {date.today()}\n\n{texte.strip()}\n")
    chemin.write_text(contenu, encoding="utf-8")
    charger_textes()
    return f"Retour enregistré ({chemin.name}) et déjà pris en compte."


# ---------- Configuration (prompt système) ----------

def enregistrer_configuration(texte):
    texte = (texte or "").strip()
    if len(texte) > TAILLE_MAX_CONFIG:
        return f"Texte trop long ({len(texte)} caractères, maximum {TAILLE_MAX_CONFIG}). Rien n'a été enregistré."
    if not texte:
        FICHIER_CONFIG.unlink(missing_ok=True)
        return "Prompt système vide : l'IA utilise uniquement sa consigne de base."
    FICHIER_CONFIG.write_text(texte + "\n", encoding="utf-8")
    return "Prompt système enregistré : il sera utilisé dès la prochaine question."


def effacer_configuration():
    return "", enregistrer_configuration("")


# ---------- Description des sources ----------

def description_sources():
    """Page « Sources » : explique d'où vient l'information et liste les fichiers réellement présents."""
    textes = sorted(f for f in (DOSSIER / "textes").iterdir()
                    if f.is_file() and f.suffix.lower() in EXTENSIONS_TEXTES)
    retours = [f for f in textes if f.name.startswith("retour_")]
    autres = [f for f in textes if not f.name.startswith("retour_")]
    zims = sorted((DOSSIER / "zims").glob("*.zim"))
    passages = {}
    for m in morceaux:
        passages[m["source"]] = passages.get(m["source"], 0) + 1

    def liste(elements, vide):
        return "<ul>" + "".join(elements) + "</ul>" if elements else f"<p class='discret'>{vide}</p>"

    li_autres = [f"<li>{html.escape(f.name)} <span class='discret'>({passages.get(f.name, 0)} passages)</span></li>"
                 for f in autres]
    li_retours = [f"<li>{html.escape(f.name)}</li>" for f in sorted(retours, reverse=True)[:5]]
    li_zims = [f"<li>{html.escape(f.name)} <span class='discret'>({f.stat().st_size / 1_000_000:.0f} Mo)</span></li>"
               for f in zims]
    return (
        "<h3>D'où viennent les réponses ?</h3>"
        "<p>L'assistant ne consulte pas internet. Il répond uniquement à partir des sources ci-dessous, "
        "qui sont toutes des fichiers présents sur cet ordinateur et lisibles par tout le monde. "
        "Chaque réponse se termine par la liste des sources utilisées ; si aucune source ne contient "
        "l'information, l'assistant doit le dire.</p>"
        "<h3>Textes (dossier « textes »)</h3>"
        "<p>Fichiers .txt, .md et .markdown. Chaque fichier est découpé en passages d'environ 150 mots. "
        "À chaque question, les passages dont le sens est le plus proche sont retenus "
        f"(seuil de pertinence : {SEUIL_TEXTES}).</p>"
        + liste(li_autres, "Aucun texte pour l'instant.") +
        "<h3>Retours d'expérience</h3>"
        "<p>Les astuces ajoutées depuis l'onglet « Ajouter un retour d'expérience » sont enregistrées "
        "dans le dossier « textes » (fichiers retour_…) et prises en compte immédiatement, "
        "comme n'importe quel autre texte.</p>"
        f"<p>{len(retours)} retour(s) enregistré(s)."
        + (" Les plus récents :" if retours else "") + "</p>"
        + (liste(li_retours, "") if retours else "") +
        "<h3>Archives ZIM (dossier « zims »)</h3>"
        "<p>Archives de documentation consultables hors ligne. Les mots-clés de la question sont "
        f"extraits en {html.escape(langue_effective())} (langue des archives). La recherche se fait ensuite par niveaux : "
        f"les pages candidates sont repérées dans toute l'archive, les {MAX_PAGES_LUES} meilleures sont lues et "
        "découpées selon leurs titres, puis les sections les plus proches de la question "
        f"(jusqu'à {NB_SECTIONS} sections dans {NB_PAGES} pages au plus) sont envoyées au modèle, "
        "chacune avec son titre complet. La taille de l'archive n'a pas d'incidence sur ce principe.</p>"
        + liste(li_zims, "Aucune archive pour l'instant.")
    )


# ---------- Lien partageable ----------

def lien_public():
    """Renvoie le lien public créé par share=True, sous forme de petit lien cliquable."""
    url = getattr(demo, "share_url", None)
    if url:
        u = html.escape(url, quote=True)
        return f'Lien partageable : <a href="{u}" target="_blank" rel="noopener">{u}</a>'
    return "Lien public indisponible (voir le message dans le terminal)"


# ---------- 5. L'interface ----------

# Palette noir et blanc
COULEUR_FOND = "#000000"      # fond de l'application (noir)
COULEUR_ACCENT = "#FFFFFF"    # accent (boutons, onglet actif, liens...) : blanc
COULEUR_TEXTE = "#FFFFFF"     # texte clair (blanc)
COULEUR_PANNEAU = "#111111"   # zones de saisie, bulles et panneaux (un cran plus clair que le fond)
COULEUR_BORDURE = "#2A2A2A"
COULEUR_SOURCES = "#00BFA6"   # ligne « Sources » sous les réponses
COULEUR_MOTS_CLES = "#9A9A9A"  # mots-clés et questions complémentaires sous les réponses (gris)

ACCENT = gr.themes.Color(
    c50="#FFFFFF", c100="#F2F2F2", c200="#E0E0E0", c300="#CCCCCC", c400="#B8B8B8",
    c500=COULEUR_ACCENT, c600="#BFBFBF", c700="#8C8C8C", c800="#4D4D4D", c900="#262626",
    c950=COULEUR_FOND, name="calcform_accent")
NEUTRE = gr.themes.Color(
    c50="#FFFFFF", c100="#E6E6E6", c200="#BDBDBD", c300="#9A9A9A", c400="#7A7A7A",
    c500="#5A5A5A", c600="#3A3A3A", c700="#2A2A2A", c800="#1A1A1A", c900=COULEUR_FOND,
    c950="#000000", name="calcform_neutre")

_couleurs = dict(
    body_background_fill=COULEUR_FOND,
    body_text_color=COULEUR_TEXTE,
    body_text_color_subdued="#BDBDBD",
    background_fill_primary=COULEUR_FOND,
    background_fill_secondary=COULEUR_PANNEAU,
    block_background_fill=COULEUR_PANNEAU,
    block_border_color=COULEUR_BORDURE,
    block_label_background_fill=COULEUR_PANNEAU,
    block_label_text_color=COULEUR_TEXTE,
    block_title_text_color=COULEUR_TEXTE,
    border_color_primary=COULEUR_BORDURE,
    border_color_accent=COULEUR_ACCENT,
    color_accent_soft="#262626",
    link_text_color=COULEUR_ACCENT,
    link_text_color_hover=COULEUR_TEXTE,
    link_text_color_visited=COULEUR_ACCENT,
    input_background_fill=COULEUR_PANNEAU,
    input_border_color=COULEUR_BORDURE,
    input_border_color_focus=COULEUR_ACCENT,
    input_placeholder_color="#9A9A9A",
    button_primary_background_fill=COULEUR_ACCENT,
    button_primary_background_fill_hover="#D9D9D9",
    button_primary_border_color=COULEUR_ACCENT,
    button_primary_text_color=COULEUR_FOND,
    button_secondary_background_fill=COULEUR_PANNEAU,
    button_secondary_background_fill_hover=COULEUR_BORDURE,
    button_secondary_border_color=COULEUR_BORDURE,
    button_secondary_text_color=COULEUR_TEXTE,
    table_even_background_fill=COULEUR_FOND,
    table_odd_background_fill=COULEUR_PANNEAU,
    code_background_fill="#0A0A0A",
)
# mêmes valeurs en mode clair et en mode sombre : l'application a toujours le même aspect
_theme = gr.themes.Base(primary_hue=ACCENT, secondary_hue=ACCENT, neutral_hue=NEUTRE,
                        font=["Poppins", "ui-sans-serif", "system-ui", "sans-serif"])
_reglages = {**_couleurs, **{nom + "_dark": valeur for nom, valeur in _couleurs.items()}}
_connus = inspect.signature(_theme.set).parameters   # ignore les réglages inconnus de votre version de Gradio
THEME = _theme.set(**{k: v for k, v in _reglages.items() if k in _connus})

# Poppins en local : placez les fichiers (.woff2, .woff ou .ttf) dans le dossier "polices"
POLICES = [("Poppins-Regular", 400, "normal"), ("Poppins-Italic", 400, "italic"),
           ("Poppins-Medium", 500, "normal"), ("Poppins-SemiBold", 600, "normal"),
           ("Poppins-Bold", 700, "normal")]
POLICES_INTER = [("Inter-Black", 900, "normal")]   # titre "Mon IA Locale" : placez Inter-Black.otf (ou .ttf/.woff2) dans "polices"
FORMATS_POLICES = {".woff2": ("woff2", "font/woff2"), ".woff": ("woff", "font/woff"),
                   ".ttf": ("truetype", "font/ttf"), ".otf": ("opentype", "font/otf")}


def css_polices():
    """@font-face de Poppins et d'Inter Black, lues depuis le dossier "polices" et intégrées à la page (aucun accès internet)."""
    regles = []
    for famille, liste in (("Poppins", POLICES), ("Inter", POLICES_INTER)):
        trouvees = 0
        for nom, graisse, style in liste:
            for ext, (format_css, mime) in FORMATS_POLICES.items():
                fichier = DOSSIER / "polices" / (nom + ext)
                if fichier.exists():
                    b64 = base64.b64encode(fichier.read_bytes()).decode()
                    regles.append(f"@font-face {{ font-family: '{famille}'; font-weight: {graisse}; font-style: {style}; "
                                  f"font-display: swap; src: url(data:{mime};base64,{b64}) format('{format_css}'); }}")
                    trouvees += 1
                    break
        if not trouvees:
            print(f"[{famille} introuvable : placez les fichiers de la police (.ttf, .otf ou .woff2) dans le dossier 'polices']")
    return "\n".join(regles)


LARGEUR_MENU = 170   # largeur en px de la colonne de gauche : logo et boutons ont la même largeur
HAUTEUR_PAGE = 640   # hauteur minimale en px commune aux trois pages (Discussion, retour d'expérience, Sources)


CSS = css_polices() + f"""
body, gradio-app, .gradio-container {{ background: {COULEUR_FOND} !important; color: {COULEUR_TEXTE}; }}
.gradio-container .prose, .gradio-container .prose * {{ color: {COULEUR_TEXTE}; }}

/* Poppins pour tous les textes (les blocs de code gardent leur police à chasse fixe) */
html, body, gradio-app, .gradio-container, .gradio-container * {{ font-family: 'Poppins', sans-serif !important; }}
.gradio-container code, .gradio-container pre, .gradio-container pre * {{ font-family: var(--font-mono), monospace !important; }}

/* titre « Mon IA Locale » à la place du logo, dans la colonne des boutons ; lien partageable discret et sans boîte, en bas à gauche */
.titre-logo {{ font-size: 42px; line-height: 1.1; letter-spacing: -0.02em; color: {COULEUR_TEXTE}; }}
.gradio-container .titre-logo, .gradio-container .titre-logo * {{ font-family: 'Inter', sans-serif !important; font-weight: 900 !important; }}
.logo-bloc, .logo-bloc > * {{ background: transparent !important; border: none !important;
    box-shadow: none !important; padding: 0 !important; margin: 0 !important; min-height: 0 !important; }}
.logo-bloc, .logo-bloc * {{ overflow: visible !important; }}   /* pas de barre de défilement à côté du titre */
.lien-partage, .lien-partage > * {{ background: transparent !important; border: none !important;
    box-shadow: none !important; padding: 0 !important; min-height: 0 !important; }}
.lien-partage, .lien-partage * {{ font-size: 11px !important; color: #9A9A9A !important; text-align: left; }}
.ligne-lien {{ display: flex !important; flex-wrap: nowrap !important; align-items: center !important;
    justify-content: flex-start !important; gap: 8px !important; margin-top: 24px !important; }}
.ligne-lien > * {{ flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; margin: 0 !important; }}
.lien-partage, .lien-partage * {{ line-height: 1.2 !important; }}
.lien-partage, .lien-partage * {{ white-space: nowrap !important; }}
.lien-partage a {{ color: {COULEUR_ACCENT} !important; text-decoration: none; }}
.lien-partage a:hover {{ text-decoration: underline; }}
.bouton-lien {{ background: transparent !important; border: none !important; box-shadow: none !important;
    color: #9A9A9A !important; font-size: 11px !important; padding: 2px 6px 2px 0 !important; min-width: 0 !important; }}
.bouton-lien:hover {{ color: {COULEUR_ACCENT} !important; }}

/* page « Sources » */
.texte-sources, .texte-sources > * {{ background: transparent !important; border: none !important;
    box-shadow: none !important; padding: 0 !important; }}
.texte-sources {{ font-size: 12px; line-height: 1.7; }}
.gradio-container .texte-sources h3 {{ font-size: 14px; font-weight: 600; margin: 22px 0 6px 0; }}
.gradio-container .texte-sources h3:first-child {{ margin-top: 0; }}
.gradio-container .texte-sources p {{ margin: 0 0 8px 0; }}
.gradio-container .texte-sources ul {{ margin: 0 0 8px 0; padding-left: 18px; list-style: none; }}
.gradio-container .texte-sources li {{ position: relative; }}
.gradio-container .texte-sources li::before {{ content: "–"; position: absolute; left: -16px; }}
.gradio-container .texte-sources .discret {{ color: #BDBDBD; font-size: 11px; }}

/* page « Ajouter un retour d'expérience » : textes plus petits (le titre de la page ne change pas) */
.page-retour :is(p, span, label, textarea, input, button) {{ font-size: 12px !important; }}
.page-retour textarea::placeholder, .page-retour input::placeholder {{ font-size: 12px !important; }}

/* le chat descend jusqu'au bas du texte de description (colonne de gauche) */
/* les 3 pages : même cadre, même position, même hauteur (celle de la colonne de gauche), défilement interne */
.colonne-droite {{ position: relative !important; min-height: {HAUTEUR_PAGE}px !important; }}
.page-contenu {{ position: absolute !important; top: 0; right: 0; bottom: 0; left: 0; overflow-y: auto !important;
    background: {COULEUR_PANNEAU} !important; border: 1px solid {COULEUR_BORDURE} !important; border-radius: 8px !important;
    padding: 18px 20px !important; margin: 0 !important; box-sizing: border-box; gap: 12px !important; }}
.titre-page, .titre-page > * {{ background: transparent !important; border: none !important; box-shadow: none !important;
    padding: 0 !important; min-height: 0 !important; }}
.gradio-container .titre-page {{ font-size: 20px; font-weight: 600; line-height: 1.2; flex: 0 0 auto !important; }}
.page-contenu > * {{ flex: 0 0 auto !important; height: auto !important; }}
.texte-sources {{ overflow: visible !important; }}
.page-chat > *:not(.titre-page) {{ flex: 1 1 auto !important; min-height: 0 !important; display: flex !important; flex-direction: column !important; }}

/* ensemble centré dans la page : menu à gauche, chat et retour d'expérience de même largeur */
.menu-lateral {{ flex: 0 0 {LARGEUR_MENU}px !important; width: {LARGEUR_MENU}px !important; max-width: {LARGEUR_MENU}px !important; min-width: {LARGEUR_MENU}px !important; align-self: stretch; gap: 8px !important; }}
.texte-credits, .texte-credits > * {{ background: transparent !important; border: none !important;
    box-shadow: none !important; padding: 0 !important; }}
.texte-credits, .texte-credits * {{ font-size: 11px !important; line-height: 1.6 !important;
    color: #BDBDBD !important; text-align: left !important; text-align-last: left !important;
    hyphens: auto !important; -webkit-hyphens: auto !important;
    word-spacing: 0 !important; margin: 0 !important; }}
.texte-credits {{ margin-top: 16px !important; }}
.menu-lateral > * {{ flex-shrink: 0 !important; }}
.onglet-lateral, .onglet-lateral:hover, .onglet-lateral:active, .onglet-lateral:focus {{
    flex: 0 0 52px !important; width: 100% !important; height: 52px !important; min-height: 52px !important; max-height: 52px !important;
    box-sizing: border-box !important; margin: 0 !important; padding: 0 14px !important;
    display: flex !important; align-items: center !important; justify-content: flex-start !important;
    text-align: left !important; white-space: normal !important; line-height: 1.2 !important;
    font-size: 13px !important; font-weight: 500 !important;
    border-width: 1px !important; border-style: solid !important; border-radius: 8px !important;
    box-shadow: none !important; transform: none !important; }}
.page-contenu > *, .page-contenu > * > *, .page-contenu .fillable {{ width: 100% !important; max-width: 100% !important;
    margin-left: 0 !important; margin-right: 0 !important; box-sizing: border-box; }}
.conteneur-central {{ width: 100% !important; max-width: 1000px; margin: 0 auto !important; }}

/* pastilles de statut à gauche des réponses : ambre = recherche, bleu = rédaction, vert = terminé, rouge = erreur */
@property --pouls {{ syntax: '<number>'; inherits: true; initial-value: 1; }}
@keyframes pouls {{ 0%, 100% {{ --pouls: 1; }} 50% {{ --pouls: .25; }} }}
.gradio-container {{ animation: pouls 1.2s ease-in-out infinite; }}   /* le battement est piloté ici, pour ne pas redémarrer à chaque mot reçu */
.gradio-container .message:has(.pastille) {{ padding-left: 16px !important; text-align: left !important; }}
.gradio-container .message:has(.pastille) :is(.prose, .md, span.chatbot, p, ul, ol, blockquote) {{ margin-left: 0 !important; padding-left: 0 !important; text-align: left !important; }}
.pastille {{ display: inline-block !important; position: relative; width: 0; height: 0; }}
.pastille::before {{ content: ""; position: absolute; left: -13px; bottom: .1em; width: 8px; height: 8px;
    border-radius: 50%; background: var(--pt); box-shadow: 0 0 6px var(--pt); }}
.pastille-recherche {{ --pt: #F5A623; }}
.pastille-redaction {{ --pt: #4DA3FF; }}
.pastille-termine {{ --pt: #3FB950; }}
.pastille-erreur {{ --pt: #F85149; }}
.pastille-recherche::before, .pastille-redaction::before {{ opacity: var(--pouls); }}
.stats-ia {{ display: inline-block; font-size: .78em; opacity: .65; font-variant-numeric: tabular-nums; letter-spacing: .01em; }}

/* sources sous les réponses du chatbot */
.gradio-container blockquote, .gradio-container blockquote * {{ color: {COULEUR_SOURCES} !important; }}
.debug-chat {{ color: {COULEUR_MOTS_CLES} !important; font-size: 13px; }}
.gradio-container blockquote {{ border-left: 3px solid {COULEUR_SOURCES} !important; background: transparent !important;
    padding: 2px 0 2px 20px !important; margin: 10px 0 !important; }}
/* dans les réponses, une règle plus haut remet tous les retraits à 0 : on rend son espace à la barre des sources */
.gradio-container .message:has(.pastille) :is(.prose, .md, span.chatbot, p, ul, ol, blockquote):is(blockquote) {{
    padding-left: 20px !important; }}

/* cases à remplir : bordure en pointillés, qui devient pleine et lumineuse quand on écrit */
.zone-saisie {{ border: 1.5px dashed {COULEUR_ACCENT} !important; transition: box-shadow .15s; }}
.zone-saisie:hover {{ box-shadow: 0 0 0 2px rgba(255, 255, 255, .15); }}
.zone-saisie:focus-within {{ border-style: solid !important; box-shadow: 0 0 0 3px rgba(255, 255, 255, .3); }}
.zone-saisie input, .zone-saisie textarea {{ cursor: text; }}
.zone-saisie input::placeholder, .zone-saisie textarea::placeholder {{ font-style: italic; opacity: .7; }}

/* cases à cocher : coche noire bien visible dans la case blanche (le coche blanc d'origine disparaissait sur fond blanc) */
.gradio-container input[type="checkbox"] {{ width: 18px !important; height: 18px !important; border: 1.5px solid #9A9A9A !important;
    border-radius: 4px !important; background-color: transparent !important; cursor: pointer; }}
.gradio-container input[type="checkbox"]:checked, .gradio-container input[type="checkbox"]:checked:hover,
.gradio-container input[type="checkbox"]:checked:focus {{ background-color: #FFFFFF !important; border-color: #FFFFFF !important;
    background-repeat: no-repeat !important; background-position: center !important; background-size: 80% 80% !important;
    background-image: url("data:image/svg+xml,%3csvg viewBox='0 0 16 16' fill='%23000000' xmlns='http://www.w3.org/2000/svg'%3e%3cpath d='M12.207 4.793a1 1 0 010 1.414l-5 5a1 1 0 01-1.414 0l-2-2a1 1 0 011.414-1.414L6.5 9.086l4.293-4.293a1 1 0 011.414 0z'/%3e%3c/svg%3e") !important; }}
"""


def logo_html():
    """Titre « Mon IA Locale » en Inter Black, avec un retour à la ligne après « IA »."""
    return '<div class="titre-logo">Mon IA<br>Locale</div>'


with gr.Blocks(title="Mon IA Locale", theme=THEME, css=CSS) as demo:
    with gr.Column(elem_classes="conteneur-central"):
        # menu à gauche (remplace les onglets du haut) et contenu à droite
        with gr.Row(equal_height=True):
            with gr.Column(scale=0, min_width=LARGEUR_MENU, elem_classes="menu-lateral"):
                gr.HTML(logo_html(), elem_classes="logo-bloc")
                onglet_chat = gr.Button("Discussion", variant="primary", elem_classes="onglet-lateral")
                onglet_retour = gr.Button("Ajouter un retour d'expérience", variant="secondary",
                                          elem_classes="onglet-lateral")
                onglet_sources = gr.Button("Sources", variant="secondary", elem_classes="onglet-lateral")
                onglet_config = gr.Button("Configuration", variant="secondary", elem_classes="onglet-lateral")
                gr.HTML("<p lang='fr'>Cet outil a été développé par Meriem Bouzouaid, Rafaël Fèvres, Altiné Gueye et Aylan Hadjam, "
                            "étudiants en L3 Design à l'université Bordeaux Montaigne dans le cadre d'un workshop "
                            "d'expérimentation des outils IA. L'idée est d'avoir à portée de main une IA locale qui "
                            "n'utilise que des données qui nous sont transparentes (soit des fichiers texte, "
                            "markdown ou des archives zim) afin de permettre un accompagnement sur des logiciels "
                            "de création.</p>", elem_classes="texte-credits")
            with gr.Column(scale=1, elem_classes="colonne-droite"):
                with gr.Column(visible=False, elem_classes="page-contenu") as page_sources:
                    gr.HTML("Sources", elem_classes="titre-page")
                    gr.Markdown("Cochez les sources que l'IA peut consulter pour répondre. "
                                "Une source décochée est ignorée à la prochaine question.")
                    cases_textes = gr.CheckboxGroup(choices=choix_textes(), value=choix_textes(),
                                                    label="Textes (dossier « textes »)")
                    cases_zims = gr.CheckboxGroup(choices=choix_zims(), value=choix_zims(),
                                                  label="Archives ZIM (dossier « zims »)")
                    connus_textes = gr.State(choix_textes())
                    contenu_sources = gr.HTML(description_sources(), elem_classes="texte-sources")
                with gr.Column(visible=True, elem_classes=["page-contenu", "page-chat"]) as page_chat:
                    gr.HTML("Discussion", elem_classes="titre-page")
                    gr.ChatInterface(fn=discuter, additional_inputs=[cases_textes, cases_zims], **{k: True for k in ("fill_width", "fill_height")
                                                     if k in inspect.signature(gr.ChatInterface.__init__).parameters})
                with gr.Column(visible=False, elem_classes=["page-contenu", "page-retour"]) as page_retour:
                    gr.HTML("Ajouter un retour d'expérience", elem_classes="titre-page")
                    gr.Markdown("Partagez ce que vous avez appris : astuce, problème rencontré, solution trouvée.  \n"
                                "Cliquez dans chaque case encadrée en pointillés pour écrire. Les champs marqués * sont obligatoires.")
                    champ_logiciel = gr.Textbox(label="Logiciel *", placeholder="Écrivez ici le nom du logiciel",
                                                elem_classes="zone-saisie")
                    champ_titre = gr.Textbox(label="Titre *", placeholder="Écrivez ici le titre de votre retour",
                                             elem_classes="zone-saisie")
                    champ_auteur = gr.Textbox(label="Auteur (facultatif)", placeholder="Écrivez ici votre nom",
                                              elem_classes="zone-saisie")
                    champ_texte = gr.Textbox(label="Votre retour d'expérience *", lines=8,
                                             placeholder="Écrivez ici votre astuce, le problème rencontré ou la solution trouvée...",
                                             elem_classes="zone-saisie")
                    bouton = gr.Button("Enregistrer")
                    statut = gr.Textbox(label="Résultat", interactive=False)
                    bouton.click(enregistrer_retour,
                                 [champ_logiciel, champ_titre, champ_auteur, champ_texte], statut).then(
                        rafraichir_cases, [cases_textes, connus_textes], [cases_textes, connus_textes])
                with gr.Column(visible=False, elem_classes="page-contenu") as page_config:
                    gr.HTML("Configuration", elem_classes="titre-page")
                    gr.Markdown("Écrivez ici un prompt système : des consignes sur le rôle, le ton, le niveau de détail "
                                "ou le format des réponses (ex : « Réponds en trois phrases maximum, comme à un débutant »). "
                                "Il s'ajoute à la consigne de base de l'IA, qui continue à répondre uniquement à partir "
                                "des sources. Il s'applique à toutes les discussions, dès la prochaine question.")
                    champ_config = gr.Textbox(label="Prompt système", lines=12, max_lines=20,
                                              value=lire_prompt_utilisateur(),
                                              placeholder="Écrivez ici vos consignes pour l'IA...",
                                              elem_classes="zone-saisie")
                    with gr.Row():
                        bouton_config = gr.Button("Enregistrer")
                        bouton_effacer = gr.Button("Effacer", variant="secondary")
                    statut_config = gr.Textbox(label="Résultat", interactive=False)
                    bouton_config.click(enregistrer_configuration, champ_config, statut_config)
                    bouton_effacer.click(effacer_configuration, None, [champ_config, statut_config])

        # lien partageable discret (petit texte, sans boîte) en bas à gauche de la page
        with gr.Row(equal_height=True, elem_classes="ligne-lien"):
            champ_lien = gr.HTML("Lien partageable : en attente...", elem_classes="lien-partage")
            bouton_lien = gr.Button("↻ Actualiser", size="sm", variant="secondary",
                                    min_width=0, scale=0, elem_classes="bouton-lien")

    PAGES = ("chat", "retour", "sources", "config")

    def afficher_page(nom):
        return (*[gr.update(visible=(nom == p)) for p in PAGES],
                *[gr.update(variant="primary" if nom == p else "secondary") for p in PAGES],
                description_sources())

    sorties_menu = [page_chat, page_retour, page_sources, page_config,
                    onglet_chat, onglet_retour, onglet_sources, onglet_config, contenu_sources]
    onglet_chat.click(lambda: afficher_page("chat"), None, sorties_menu)
    onglet_retour.click(lambda: afficher_page("retour"), None, sorties_menu)
    onglet_sources.click(lambda: afficher_page("sources"), None, sorties_menu)
    onglet_sources.click(rafraichir_cases, [cases_textes, connus_textes], [cases_textes, connus_textes])
    onglet_config.click(lambda: afficher_page("config"), None, sorties_menu)
    demo.load(lien_public, None, champ_lien)
    bouton_lien.click(lien_public, None, champ_lien)

print("Chargement de vos textes...")
charger_textes()
print("Prêt : le navigateur va s'ouvrir.")
demo.launch(share=True, inbrowser=True)