# 📩 Spam Detector - Email / SMS

## Description

Ce projet est une application de détection automatique de messages **SPAM** et **NOT SPAM** basée sur le **Machine Learning supervisé** et le **traitement automatique du langage naturel**, aussi appelé **NLP**.

L’objectif est d’analyser automatiquement le contenu d’un SMS ou d’un email afin de déterminer s’il s’agit d’un message indésirable ou d’un message normal.

Le projet utilise le dataset **SMS Spam Collection**, un dataset très connu dans les projets de classification de texte.

Une interface simple est développée avec **Streamlit** afin de permettre à l’utilisateur de saisir un message et d’obtenir directement une prédiction.

---

## Objectif

L’objectif principal de ce projet est de construire un pipeline complet de Machine Learning pour la classification automatique de messages textuels.

Le projet vise à :

- charger et explorer un dataset réel de SMS ;
- comprendre la structure des données ;
- nettoyer les messages textuels ;
- analyser la distribution des classes ;
- visualiser les données ;
- transformer les textes en vecteurs numériques avec TF-IDF ;
- implémenter un modèle **Naive Bayes Multinomial from scratch** ;
- entraîner un modèle **Logistic Regression** ;
- comparer les performances des deux modèles ;
- analyser les résultats avec des métriques adaptées ;
- sélectionner le meilleur modèle ;
- sauvegarder le modèle final ;
- créer une interface Streamlit simple ;
- permettre à l’utilisateur de tester un message en temps réel.

---

## Problématique

Les SMS et emails indésirables sont très fréquents. Ils peuvent contenir :

- des publicités non désirées ;
- des liens frauduleux ;
- des tentatives de phishing ;
- des arnaques ;
- des messages commerciaux automatiques ;
- des offres trompeuses.

La problématique est donc la suivante :

> Comment détecter automatiquement si un message est un SPAM ou un message normal à partir de son contenu textuel ?

Ce problème est traité comme une tâche de **classification binaire** :

```txt
0 = NOT SPAM
1 = SPAM
```

Le modèle apprend à partir de messages déjà étiquetés afin de prédire la classe d’un nouveau message.

---

## Ce que fait le projet

Le projet prend un message texte en entrée et retourne une prédiction :

```txt
SPAM
```

ou :

```txt
NOT SPAM
```

Le fonctionnement général est le suivant :

```txt
Message brut
→ Nettoyage du texte
→ Transformation avec TF-IDF
→ Prédiction avec le modèle entraîné
→ Affichage du résultat dans Streamlit
```

Exemple de message SPAM :

```txt
Congratulations! You won a free iPhone. Click here now!
```

Résultat attendu :

```txt
SPAM
```

Exemple de message NOT SPAM :

```txt
Hey, are we still meeting at 6 today?
```

Résultat attendu :

```txt
NOT SPAM
```

L’application affiche également :

- la prédiction finale ;
- les probabilités associées aux deux classes ;
- le message après nettoyage ;
- une explication simple du fonctionnement du modèle.

---

## Dataset utilisé

Le dataset utilisé est le **SMS Spam Collection Dataset**.

Lien Kaggle :

```txt
https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
```

Le fichier utilisé dans le projet est :

```txt
data/spam.csv
```

Le dataset contient principalement deux colonnes :

```txt
v1 → label du message
v2 → contenu du message
```

Dans le projet, ces colonnes sont renommées :

```txt
label   → classe du message
message → contenu textuel du message
```

Les classes sont :

```txt
ham  = message normal / NOT SPAM
spam = message indésirable / SPAM
```

Distribution des classes :

```txt
ham  = 4825 messages
spam = 747 messages
```

Le dataset est donc déséquilibré, car il contient beaucoup plus de messages normaux que de spams.

Ce déséquilibre est important à prendre en compte lors de l’évaluation du modèle.

---

## Structure du projet

```txt
spam-detector-project/
│
├── data/
│   └── spam.csv
│
├── notebooks/
│   └── spam_detector_analysis.ipynb
│
├── app.py
├── spam_model.pkl
├── tfidf_vectorizer.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

Description des fichiers principaux :

```txt
data/spam.csv
```

Contient le dataset utilisé pour entraîner les modèles.

```txt
notebooks/spam_detector_analysis.ipynb
```

Contient toute l’analyse du projet : exploration, nettoyage, visualisations, TF-IDF, modèles, évaluation, comparaison et sauvegarde.

```txt
app.py
```

Contient l’interface Streamlit.

```txt
spam_model.pkl
```

Contient le modèle final sauvegardé.

```txt
tfidf_vectorizer.pkl
```

Contient le vectorizer TF-IDF sauvegardé.

```txt
requirements.txt
```

Contient les dépendances nécessaires au projet.

---

## Les étapes du projet

### Étape 1 : Création de l’environnement virtuel

Un environnement virtuel Python est créé afin d’isoler les dépendances du projet.

```bash
python -m venv .venv
```

Activation sous Windows PowerShell :

```bash
.\.venv\Scripts\Activate.ps1
```

Installation des dépendances :

```bash
pip install -r requirements.txt
```

---

### Étape 2 : Chargement du dataset

Le dataset est chargé avec Pandas :

```python
df = pd.read_csv("../data/spam.csv", encoding="latin-1")
```

Cette étape permet de lire le fichier CSV et de le transformer en DataFrame.

---

### Étape 3 : Exploration des données

Cette étape sert à comprendre le dataset avant de construire le modèle.

Les opérations réalisées sont :

- affichage des premières lignes ;
- affichage des colonnes ;
- suppression des colonnes inutiles ;
- renommage des colonnes ;
- vérification des valeurs manquantes ;
- analyse de la distribution des classes.

Les colonnes utiles sont :

```txt
label
message
```

---

### Étape 4 : Nettoyage du texte

Les messages sont nettoyés afin de réduire le bruit dans les données.

Les opérations de nettoyage sont :

- conversion en minuscules ;
- suppression des liens web ;
- suppression des chiffres ;
- suppression de la ponctuation ;
- suppression des espaces inutiles.

Exemple :

```txt
Message original :
Congratulations!!! You won 1000$ click www.fake.com

Message nettoyé :
congratulations you won click
```

Le nettoyage permet d’obtenir des textes plus simples et plus homogènes avant l’entraînement.

---

### Étape 5 : Visualisation des données

Des visualisations sont réalisées afin de mieux comprendre le dataset :

- distribution des messages SPAM et NOT SPAM ;
- WordCloud des messages SPAM ;
- WordCloud des messages NOT SPAM ;
- comparaison des modèles ;
- matrice de confusion.

Ces visualisations permettent d’interpréter les données et les résultats.

---

### Étape 6 : Transformation du texte avec TF-IDF

Les messages textuels sont transformés en vecteurs numériques avec TF-IDF.

Cette étape est indispensable, car les modèles de Machine Learning ne comprennent pas directement du texte brut.

---

### Étape 7 : Entraînement des modèles

Deux modèles sont utilisés :

```txt
1. Naive Bayes Multinomial from scratch
2. Logistic Regression
```

Le premier modèle est implémenté manuellement afin de mieux comprendre son fonctionnement interne.

Le deuxième modèle est entraîné avec Scikit-learn afin d’obtenir un modèle performant et adapté à l’application finale.

---

### Étape 8 : Évaluation des modèles

Les modèles sont évalués avec plusieurs métriques :

- accuracy ;
- precision ;
- recall ;
- F1-score ;
- matrice de confusion.

Comme le dataset est déséquilibré, l’accuracy seule n’est pas suffisante.

Le recall de la classe **SPAM** est particulièrement important, car il indique la capacité du modèle à détecter les vrais spams.

---

### Étape 9 : Comparaison des modèles

Les performances de Naive Bayes Multinomial from scratch et Logistic Regression sont comparées.

Cette comparaison permet de choisir le modèle le plus adapté pour l’application finale.

---

### Étape 10 : Sélection du meilleur modèle

Le modèle Logistic Regression est retenu car il obtient de meilleurs résultats, notamment pour la détection des vrais spams.

---

### Étape 11 : Sauvegarde du modèle

Le meilleur modèle est sauvegardé avec Joblib :

```txt
spam_model.pkl
```

Le vectorizer TF-IDF est aussi sauvegardé :

```txt
tfidf_vectorizer.pkl
```

Ces deux fichiers sont utilisés ensuite par l’interface Streamlit.

---

### Étape 12 : Création de l’interface Streamlit

Une interface simple est développée avec Streamlit.

Elle permet de :

- saisir un message ;
- cliquer sur un bouton d’analyse ;
- afficher SPAM ou NOT SPAM ;
- afficher les probabilités ;
- afficher le message nettoyé ;
- expliquer brièvement le fonctionnement de l’application.

---

## Pourquoi utiliser TF-IDF ?

Les modèles de Machine Learning ne comprennent pas directement les phrases.

Un message comme :

```txt
you won a free prize
```

doit être transformé en vecteur numérique.

C’est le rôle de **TF-IDF**.

TF-IDF signifie :

```txt
TF  = Term Frequency
IDF = Inverse Document Frequency
```

### TF : Term Frequency

TF mesure la fréquence d’un mot dans un message.

Si un mot apparaît souvent dans un message, il peut être important pour ce message.

### IDF : Inverse Document Frequency

IDF réduit l’importance des mots qui apparaissent dans presque tous les messages.

Par exemple, des mots comme :

```txt
the
is
to
you
```

sont fréquents mais peu utiles pour distinguer un spam d’un message normal.

À l’inverse, des mots comme :

```txt
winner
prize
claim
urgent
cash
free
```

peuvent être plus utiles pour détecter un spam.

### Pourquoi TF-IDF est adapté à ce projet ?

TF-IDF est utilisé dans ce projet parce qu’il :

- transforme le texte en données numériques ;
- donne plus d’importance aux mots discriminants ;
- réduit l’importance des mots trop fréquents ;
- fonctionne bien avec les modèles classiques de classification ;
- est simple, rapide et interprétable ;
- est adapté aux petits et moyens datasets textuels.

Un mot seul ne suffit pas toujours pour décider si un message est spam.

Par exemple, le mot **free** peut apparaître dans un spam :

```txt
Free prize now!
```

mais aussi dans un message normal :

```txt
Are you free tonight?
```

Le modèle doit donc analyser l’ensemble du message, pas seulement un seul mot.

---

## Pourquoi utiliser un modèle from scratch ?

Dans ce projet, le modèle **Naive Bayes Multinomial** est implémenté from scratch.

L’objectif est de mieux comprendre le fonctionnement interne de l’algorithme au lieu d’utiliser uniquement une fonction prête à l’emploi.

Cette implémentation permet de comprendre :

- comment le modèle calcule la probabilité de chaque classe ;
- comment il calcule la probabilité des mots dans chaque classe ;
- comment il produit une prédiction ;
- pourquoi les logarithmes sont utilisés ;
- pourquoi le lissage de Laplace est nécessaire ;
- comment les scores des classes sont comparés.

Le but est donc pédagogique.

Cela montre qu’on ne se contente pas d’utiliser une bibliothèque, mais qu’on comprend aussi la logique mathématique du modèle.

---

## Modèle 1 : Naive Bayes Multinomial from scratch

### Principe général

Naive Bayes est un algorithme de classification basé sur le théorème de Bayes.

Pour un message donné, le modèle cherche à comparer :

```txt
P(SPAM | message)
P(NOT SPAM | message)
```

Il choisit ensuite la classe qui a la probabilité la plus élevée.

La formule générale est :

```txt
P(C | X) = P(X | C) × P(C) / P(X)
```

Avec :

```txt
C = classe : SPAM ou NOT SPAM
X = mots du message
```

---

### Exemple simple

Pour un message :

```txt
free prize
```

Le modèle calcule :

```txt
Score(SPAM) =
P(SPAM) × P(free | SPAM) × P(prize | SPAM)
```

et :

```txt
Score(NOT SPAM) =
P(NOT SPAM) × P(free | NOT SPAM) × P(prize | NOT SPAM)
```

La classe avec le score le plus élevé est choisie.

---

### Pourquoi “Naive” ?

Le modèle est appelé “Naive” car il suppose que les mots sont indépendants les uns des autres.

Cela signifie qu’il considère les mots séparément.

En réalité, les mots dépendent souvent du contexte, mais cette approximation fonctionne bien pour de nombreux problèmes de classification de texte.

---

### Pourquoi “Multinomial” ?

La version Multinomial est adaptée aux données textuelles représentées par des fréquences ou des scores de mots.

Dans ce projet, elle est appliquée aux vecteurs TF-IDF.

---

### Pourquoi utiliser les logarithmes ?

Naive Bayes multiplie plusieurs petites probabilités.

Cela peut produire des valeurs extrêmement petites et causer des problèmes numériques.

Pour éviter cela, on utilise les logarithmes.

Une multiplication devient une addition :

```txt
log(a × b) = log(a) + log(b)
```

Le score devient :

```txt
score = log(P(classe)) + somme(TF-IDF_mot × log(P(mot | classe)))
```

---

### Pourquoi utiliser le lissage de Laplace ?

Si un mot n’apparaît jamais dans une classe pendant l’entraînement, sa probabilité peut devenir zéro.

Cela peut annuler tout le score de la classe.

Pour éviter ce problème, on utilise le lissage de Laplace :

```txt
alpha = 1.0
```

Cela ajoute une petite valeur à chaque mot pour éviter les probabilités nulles.

---

### Résultats de Naive Bayes from scratch

Résultats obtenus :

```txt
Accuracy : 96.6 %
Precision SPAM : 99 %
Recall SPAM : 75 %
F1-score SPAM : 85 %
```

Interprétation :

- le modèle obtient une bonne performance globale ;
- la précision SPAM est très élevée ;
- lorsqu’il prédit SPAM, il se trompe rarement ;
- cependant, le recall SPAM est plus faible ;
- cela signifie que certains vrais spams ne sont pas détectés.

---

## Modèle 2 : Logistic Regression

### Principe général

Logistic Regression est un modèle de classification supervisée.

Malgré son nom, ce n’est pas un modèle utilisé ici pour prédire une valeur continue.  
Il est utilisé pour prédire une classe.

Dans ce projet, les classes sont :

```txt
NOT SPAM
SPAM
```

Le modèle apprend un poids pour chaque caractéristique du vecteur TF-IDF.

Certains mots peuvent pousser la prédiction vers SPAM.

Exemples :

```txt
winner
claim
urgent
cash
prize
```

D’autres peuvent pousser vers NOT SPAM.

Exemples :

```txt
meeting
home
today
ok
```

---

### Fonctionnement mathématique

Logistic Regression calcule un score :

```txt
z = w1x1 + w2x2 + ... + wnxn + b
```

Puis ce score est transformé en probabilité avec la fonction sigmoïde :

```txt
P(y=1 | X) = 1 / (1 + e^(-z))
```

Si la probabilité est élevée, le message est classé SPAM.  
Si elle est faible, le message est classé NOT SPAM.

---

### Gestion du déséquilibre des classes

Le dataset contient beaucoup plus de messages NOT SPAM que de messages SPAM.

Pour mieux gérer ce déséquilibre, Logistic Regression est entraînée avec :

```python
class_weight="balanced"
```

Cela permet de donner plus d’importance à la classe minoritaire, c’est-à-dire SPAM.

---

### Résultats de Logistic Regression

Résultats obtenus :

```txt
Accuracy : 98.2 %
Precision SPAM : 94 %
Recall SPAM : 92 %
F1-score SPAM : 93 %
```

Interprétation :

- le modèle obtient une meilleure accuracy ;
- il détecte davantage de vrais spams ;
- le recall SPAM est nettement meilleur ;
- le F1-score SPAM est également meilleur ;
- le modèle est plus équilibré.

---

## Pourquoi comparer deux modèles ?

Dans un projet Machine Learning sérieux, il ne faut pas choisir un modèle au hasard.

Comparer plusieurs modèles permet de :

- comprendre les forces et limites de chaque modèle ;
- vérifier lequel fonctionne le mieux ;
- choisir le modèle final avec des métriques objectives ;
- éviter de se baser uniquement sur une intuition ;
- améliorer la crédibilité du projet.

Dans ce projet, la comparaison est faite entre :

```txt
Naive Bayes Multinomial from scratch
Logistic Regression
```

La comparaison utilise :

- accuracy ;
- precision ;
- recall ;
- F1-score ;
- matrice de confusion.

Comme le dataset est déséquilibré, l’accuracy seule n’est pas suffisante.

Le recall de la classe **SPAM** est très important, car il indique combien de vrais spams sont correctement détectés.

---

## Pourquoi Logistic Regression est retenue ?

Le modèle final retenu est :

```txt
Logistic Regression
```

Il est retenu parce qu’il obtient de meilleurs résultats que Naive Bayes from scratch.

Comparaison :

```txt
Naive Bayes from scratch :
Accuracy = 96.6 %
Recall SPAM = 75 %
F1-score SPAM = 85 %

Logistic Regression :
Accuracy = 98.2 %
Recall SPAM = 92 %
F1-score SPAM = 93 %
```

Même si Naive Bayes a une précision SPAM très élevée, il rate plus de vrais spams.

Logistic Regression détecte beaucoup plus de spams réels.

Dans une application anti-spam, le recall SPAM est très important, car on veut éviter de laisser passer trop de messages indésirables.

Logistic Regression offre donc un meilleur équilibre entre :

- performance globale ;
- détection des spams ;
- limitation des fausses alertes ;
- stabilité du modèle.

---

## Matrice de confusion du modèle final

La matrice de confusion obtenue avec Logistic Regression est :

```txt
958 messages NOT SPAM correctement classés
137 messages SPAM correctement détectés
8 messages NOT SPAM classés SPAM par erreur
12 messages SPAM classés NOT SPAM par erreur
```

Interprétation :

```txt
Vrais négatifs  = 958
Vrais positifs  = 137
Faux positifs   = 8
Faux négatifs   = 12
```

Les faux positifs correspondent à des messages normaux classés à tort comme spam.

Les faux négatifs correspondent à des spams qui ne sont pas détectés.

Le modèle final fait peu d’erreurs et présente un bon équilibre.

---

## Sauvegarde du modèle

Le meilleur modèle est sauvegardé avec Joblib :

```txt
spam_model.pkl
```

Le vectorizer TF-IDF est également sauvegardé :

```txt
tfidf_vectorizer.pkl
```

Le vectorizer est indispensable, car l’application Streamlit doit transformer les nouveaux messages exactement de la même façon que pendant l’entraînement.

Sans le même vectorizer, le modèle ne pourrait pas interpréter correctement les nouveaux messages.

---

## Interface Streamlit

Une interface simple est développée avec Streamlit.

Elle permet à l’utilisateur de :

- saisir un message ;
- cliquer sur un bouton d’analyse ;
- voir si le message est SPAM ou NOT SPAM ;
- voir les probabilités associées aux deux classes ;
- voir le message nettoyé ;
- comprendre brièvement le fonctionnement du pipeline.

Pipeline utilisé dans l’interface :

```txt
Message utilisateur
→ Nettoyage du texte
→ Transformation TF-IDF
→ Prédiction avec Logistic Regression
→ Affichage du résultat
```

---

## Installation du projet

### 1. Cloner le projet

```bash
git clone https://github.com/ton-username/spam-detector-project.git
cd spam-detector-project
```

### 2. Créer un environnement virtuel

```bash
python -m venv .venv
```

### 3. Activer l’environnement virtuel

Sous Windows PowerShell :

```bash
.\.venv\Scripts\Activate.ps1
```

Sous Windows CMD :

```bash
.venv\Scripts\activate
```

Sous macOS / Linux :

```bash
source .venv/bin/activate
```

### 4. Installer les dépendances

```bash
pip install -r requirements.txt
```

---

## Lancer l’application

```bash
streamlit run app.py
```

ou :

```bash
python -m streamlit run app.py
```

---

## Exemples de test

### Exemple SPAM

```txt
Congratulations! You won a free iPhone. Click here now!
```

Résultat attendu :

```txt
SPAM
```

### Exemple NOT SPAM

```txt
Hey, are we still meeting at 6 today?
```

Résultat attendu :

```txt
NOT SPAM
```

---

## Résultats de tests manuels

### Message SPAM

```txt
Message original :
Congratulations! You won a free iPhone. Click here now!

Message nettoyé :
congratulations you won a free iphone click here now

Probabilité NOT SPAM : 0.195
Probabilité SPAM : 0.805

Résultat final : SPAM
```

### Message NOT SPAM

```txt
Message original :
Hey, are we still meeting at 6 today?

Message nettoyé :
hey are we still meeting at today

Probabilité NOT SPAM : 0.937
Probabilité SPAM : 0.063

Résultat final : NOT SPAM
```

---

## Compétences démontrées

Ce projet démontre des compétences en :

- Machine Learning supervisé ;
- Natural Language Processing ;
- nettoyage de texte ;
- vectorisation TF-IDF ;
- implémentation d’un modèle from scratch ;
- comparaison de modèles ;
- gestion d’un dataset déséquilibré ;
- évaluation avec accuracy, precision, recall et F1-score ;
- interprétation d’une matrice de confusion ;
- visualisation de données ;
- création d’une interface Streamlit ;
- structuration d’un projet Data Science pour GitHub.

---

## Conclusion

Ce projet présente une démarche complète de Data Science appliquée à la détection de spam.

Il commence par l’analyse et le nettoyage des données, puis transforme les messages avec TF-IDF afin de les rendre exploitables par des modèles de Machine Learning.

Le modèle Naive Bayes Multinomial est implémenté from scratch pour mieux comprendre son fonctionnement interne.

Une comparaison est ensuite réalisée avec Logistic Regression.

Les résultats montrent que Logistic Regression offre de meilleures performances, notamment pour la détection des vrais spams.

Le modèle final est intégré dans une interface Streamlit permettant de tester des messages en temps réel.

---

## Auteur

Projet réalisé par **Mohammed Reda AISSAOUI**.

Profil : Machine Learning, NLP, Data Science, Vision par Ordinateur.

---

## Améliorations possibles

Ce projet peut être amélioré avec :

- détection des liens suspects ;
- ajout d'une variable indiquant la présence d'un lien ;
- analyse du nombre de mots en majuscules ;
- analyse du nombre de points d'exclamation ;
- analyse de la longueur du message ;
- support multilingue français / anglais ;
- comparaison avec Random Forest, SVM ou XGBoost ;
- utilisation de modèles avancés comme BERT ;
- utilisation de modèles francophones comme CamemBERT ;
- déploiement sur Streamlit Cloud ou Hugging Face Spaces ;
- historique des prédictions dans l'interface ;
- ajout d'un tableau de bord de monitoring ;
- amélioration de l'explicabilité avec les mots les plus influents dans la prédiction.