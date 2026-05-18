# =============================================================================
# SCRIPT R COMPLET - Analyse Multivariée de la Satisfaction des Passagers Aériens
# =============================================================================
# Auteur: Maryem jbeli et sirine beajoui
# Date: Mai 2026
# Module: Méthodes Statistiques et Étude de Données
# 
# CONTENU:
#   1. Chargement des packages
#   2. Chargement et préparation des données
#   3. Analyse en Composantes Principales (ACP)
#   4. Classification Ascendante Hiérarchique (CAH)
#   5. K-means Clustering
#   6. Modélisation Forêt Aléatoire
#   7. Interprétabilité SHAP et LIME
#   8. Visualisations et exports
# =============================================================================

# =============================================================================
# 0. CONFIGURATION
# =============================================================================
rm(list = ls())
set.seed(42)
options(scipen = 999)

# Répertoire de travail (à adapter)
# setwd("/chemin/vers/votre/projet")

# =============================================================================
# 1. INSTALLATION ET CHARGEMENT DES PACKAGES
# =============================================================================

packages <- c(
  "tidyverse",      # Manipulation de données et visualisation
  "FactoMineR",     # ACP, AFC, ACM
  "factoextra",     # Visualisation ACP
  "cluster",        # Clustering (silhouette, pam)
  "ggplot2",        # Visualisation
  "corrplot",       # Matrice de corrélation
  "gridExtra",      # Grille de graphiques
  "knitr",          # R Markdown
  "kableExtra",     # Tables élégantes
  "caret",          # Machine learning (train/test split)
  "randomForest",   # Forêt aléatoire (alternative)
  "ranger",         # Forêt aléatoire rapide
  "DALEX",          # Interprétabilité de modèles
  "iml",            # Interprétabilité ML
  "shapper",        # SHAP en R
  "fastDummies",    # Encodage dummy
  "scales",         # Échelles ggplot
  "ggrepel",        # Labels ggplot
  "viridis",        # Palettes de couleurs
  "plotly",         # Graphiques interactifs
  "pROC"            # Courbes ROC
)

# Installation automatique des packages manquants
for(pkg in packages){
  if(!require(pkg, character.only = TRUE, quietly = TRUE)){
    install.packages(pkg, repos = "https://cloud.r-project.org/")
    library(pkg, character.only = TRUE)
  }
}

cat("=== Tous les packages sont chargés ===\n")

# =============================================================================
# 2. CHARGEMENT DES DONNÉES
# =============================================================================
# Télécharger le dataset depuis Kaggle:
# https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction
# Placer les fichiers train.csv et test.csv dans le répertoire de travail

# Chargement
train <- read_csv("data/train.csv", show_col_types = FALSE)
test <- read_csv("data/test.csv", show_col_types = FALSE)

# Fusion des datasets
df <- bind_rows(train, test)

cat("Dimensions du dataset fusionné:", nrow(df), "x", ncol(df), "\n")
cat("Variables:", paste(names(df), collapse = ", "), "\n")

# =============================================================================
# 3. PRÉPARATION DES DONNÉES
# =============================================================================

# 3.1 Suppression de la colonne ID
df <- df %>% select(-id)

# 3.2 Gestion des valeurs manquantes
cat("\n--- Valeurs manquantes ---\n")
print(colSums(is.na(df)))

# Imputation du retard à l'arrivée par la médiane conditionnelle
df$`Arrival Delay in Minutes`[is.na(df$`Arrival Delay in Minutes`)] <- 
  median(df$`Arrival Delay in Minutes`, na.rm = TRUE)

# 3.3 Renommage des colonnes pour faciliter la manipulation
df <- df %>%
  rename(
    Gender = Gender,
    Customer_Type = `Customer Type`,
    Age = Age,
    Travel_Type = `Type of Travel`,
    Class = Class,
    Flight_Distance = `Flight Distance`,
    Wifi = `Inflight wifi service`,
    Time_Convenient = `Departure/Arrival time convenient`,
    Online_Booking = `Ease of Online booking`,
    Gate_Location = `Gate location`,
    Food = `Food and drink`,
    Online_Boarding = `Online boarding`,
    Seat_Comfort = `Seat comfort`,
    Entertainment = `Inflight entertainment`,
    Onboard_Service = `On-board service`,
    Leg_Room = `Leg room service`,
    Baggage = `Baggage handling`,
    Checkin = `Checkin service`,
    Inflight_Service = `Inflight service`,
    Cleanliness = Cleanliness,
    Departure_Delay = `Departure Delay in Minutes`,
    Arrival_Delay = `Arrival Delay in Minutes`,
    Satisfaction = satisfaction
  )

# 3.4 Conversion de la cible en facteur
df$Satisfaction <- factor(df$Satisfaction, 
                          levels = c("neutral or dissatisfied", "satisfied"))

# 3.5 Standardisation des variables continues
numeric_vars <- c("Age", "Flight_Distance", "Departure_Delay", "Arrival_Delay")

df_scaled <- df %>%
  mutate(across(all_of(numeric_vars), ~scale(.)[,1], .names = "{col}_z"))

# 3.6 Encodage des variables catégorielles
df_model <- df_scaled %>%
  mutate(
    Gender_Male = ifelse(Gender == "Male", 1, 0),
    Loyal_Customer = ifelse(Customer_Type == "Loyal Customer", 1, 0),
    Business_Travel = ifelse(Travel_Type == "Business travel", 1, 0),
    Class_Business = ifelse(Class == "Business", 1, 0),
    Class_Eco = ifelse(Class == "Eco", 1, 0),
    Satisfaction_Bin = ifelse(Satisfaction == "satisfied", 1, 0)
  )

cat("\n=== Préparation terminée ===\n")

# =============================================================================
# 4. ANALYSE EN COMPOSANTES PRINCIPALES (ACP)
# =============================================================================

# 4.1 Sélection des variables de satisfaction (échelle Likert)
satisfaction_vars <- c("Wifi", "Time_Convenient", "Online_Booking", 
                       "Gate_Location", "Food", "Online_Boarding",
                       "Seat_Comfort", "Entertainment", "Onboard_Service",
                       "Leg_Room", "Baggage", "Checkin", 
                       "Inflight_Service", "Cleanliness")

# Sous-échantillon pour performance (5000 obs)
set.seed(42)
df_acp <- df[sample(1:nrow(df), 5000), ]

# 4.2 Réalisation de l'ACP
res_acp <- PCA(df_acp[, satisfaction_vars], 
               scale.unit = TRUE, 
               graph = FALSE,
               ncp = 10)

# 4.3 Variance expliquée
cat("\n--- Variance expliquée ---\n")
print(res_acp$eig[1:10, ])

# 4.4 Visualisations ACP
# Eboulis des valeurs propres
p1 <- fviz_eig(res_acp, addlabels = TRUE, ylim = c(0, 25)) +
  ggtitle("Eboulis des valeurs propres")

# Cercle des corrélations
p2 <- fviz_pca_var(res_acp, col.var = "contrib",
                   gradient.cols = c("#00AFBB", "#E7B800", "#FC4E07"),
                   repel = TRUE) +
  ggtitle("Cercle des corrélations")

# Projection des individus par satisfaction
p3 <- fviz_pca_ind(res_acp, geom.ind = "point",
                   col.ind = df_acp$Satisfaction,
                   palette = c("#FC4E07", "#00AFBB"),
                   addEllipses = TRUE,
                   legend.title = "Satisfaction") +
  ggtitle("Projection des individus")

# Sauvegarde
ggsave("acp_eboulis.png", p1, width = 8, height = 6, dpi = 300)
ggsave("acp_cercle.png", p2, width = 8, height = 6, dpi = 300)
ggsave("acp_individus.png", p3, width = 8, height = 6, dpi = 300)

cat("\n=== ACP terminée ===\n")

# =============================================================================
# 5. CLASSIFICATION ASCENDANTE HIÉRARCHIQUE (CAH)
# =============================================================================

# 5.1 Préparation des données
cluster_vars <- c("Age", "Flight_Distance", satisfaction_vars, 
                  "Departure_Delay", "Arrival_Delay")

cluster_data <- df_acp[, cluster_vars] %>% scale()

# 5.2 Matrice de distances et CAH
dist_matrix <- dist(cluster_data, method = "euclidean")
hc <- hclust(dist_matrix, method = "ward.D2")

# 5.3 Dendrogramme
p_dendro <- fviz_dend(hc, k = 4,
                      cex = 0.5,
                      k_colors = c("#2E9FDF", "#00AFBB", "#E7B800", "#FC4E07"),
                      rect = TRUE, rect_fill = TRUE) +
  ggtitle("Dendrogramme CAH (Ward, k=4)")

ggsave("cah_dendrogramme.png", p_dendro, width = 10, height = 6, dpi = 300)

# 5.4 Découpage en 4 clusters
df_acp$Cluster_CAH <- cutree(hc, k = 4)

cat("\n=== CAH terminée ===\n")

# =============================================================================
# 6. K-MEANS CLUSTERING
# =============================================================================

# 6.1 Détermination du nombre optimal de clusters (méthode du coude)
set.seed(42)
fviz_nbclust(cluster_data, kmeans, method = "wss") +
  ggtitle("Méthode du coude")

ggsave("kmeans_coude.png", width = 8, height = 6, dpi = 300)

# 6.2 K-means avec k=4
set.seed(42)
kmeans_res <- kmeans(cluster_data, centers = 4, nstart = 25, iter.max = 100)

# 6.3 Visualisation
p_kmeans <- fviz_cluster(kmeans_res, data = cluster_data,
                         palette = c("#2E9FDF", "#00AFBB", "#E7B800", "#FC4E07"),
                         geom = "point", ellipse.type = "convex") +
  ggtitle("K-means (k=4)")

ggsave("kmeans_clusters.png", p_kmeans, width = 8, height = 6, dpi = 300)

# 6.4 Attribution des clusters
df_acp$Cluster_KM <- as.factor(kmeans_res$cluster)

# 6.5 Profilage des clusters
cluster_profile <- df_acp %>%
  group_by(Cluster_KM) %>%
  summarise(
    N = n(),
    Age_Moy = round(mean(Age), 1),
    Distance_Moy = round(mean(Flight_Distance), 0),
    Wifi_Moy = round(mean(Wifi), 2),
    Boarding_Moy = round(mean(Online_Boarding), 2),
    Seat_Moy = round(mean(Seat_Comfort), 2),
    Entertainment_Moy = round(mean(Entertainment), 2),
    Service_Moy = round(mean(Onboard_Service), 2),
    Clean_Moy = round(mean(Cleanliness), 2),
    Delay_Moy = round(mean(Departure_Delay), 1),
    Taux_Satisfaction = round(mean(Satisfaction == "satisfied") * 100, 1),
    .groups = "drop"
  )

print(cluster_profile)

# 6.6 Validation par silhouette
sil <- silhouette(kmeans_res$cluster, dist(cluster_data))
p_sil <- fviz_silhouette(sil, 
                         palette = c("#2E9FDF", "#00AFBB", "#E7B800", "#FC4E07")) +
  ggtitle("Silhouette des clusters")

ggsave("kmeans_silhouette.png", p_sil, width = 8, height = 6, dpi = 300)

cat("Score silhouette moyen:", round(mean(sil[, 3]), 3), "\n")
cat("\n=== K-means terminé ===\n")

# =============================================================================
# 7. MODÉLISATION - FORÊT ALÉATOIRE
# =============================================================================

# 7.1 Préparation des données (équilibrage)
set.seed(42)
df_satisfied <- df_model %>% filter(Satisfaction_Bin == 1) %>% sample_n(15000)
df_dissatisfied <- df_model %>% filter(Satisfaction_Bin == 0) %>% sample_n(15000)
df_balanced <- bind_rows(df_satisfied, df_dissatisfied) %>% sample_frac(1)

# 7.2 Variables explicatives
predictors <- c("Age", "Flight_Distance",
                "Wifi", "Time_Convenient", "Online_Booking",
                "Gate_Location", "Food", "Online_Boarding",
                "Seat_Comfort", "Entertainment", "Onboard_Service",
                "Leg_Room", "Baggage", "Checkin", "Inflight_Service",
                "Cleanliness", "Departure_Delay", "Arrival_Delay",
                "Gender_Male", "Loyal_Customer", "Business_Travel",
                "Class_Business", "Class_Eco")

# 7.3 Split train/test
set.seed(42)
train_idx <- createDataPartition(df_balanced$Satisfaction_Bin, p = 0.7, list = FALSE)
train_data <- df_balanced[train_idx, ]
test_data <- df_balanced[-train_idx, ]

# 7.4 Entraînement Forêt Aléatoire (ranger)
set.seed(42)
rf_model <- ranger(
  formula = as.factor(Satisfaction_Bin) ~ .,
  data = train_data[, c(predictors, "Satisfaction_Bin")],
  num.trees = 200,
  mtry = 5,
  min.node.size = 10,
  importance = "impurity",
  probability = TRUE,
  num.threads = 4
)

# 7.5 Prédictions
pred_prob <- predict(rf_model, data = test_data[, predictors])$predictions[, 2]
pred_class <- ifelse(pred_prob > 0.5, 1, 0)

# 7.6 Évaluation
conf_matrix <- confusionMatrix(
  factor(pred_class, levels = c(0, 1)),
  factor(test_data$Satisfaction_Bin, levels = c(0, 1))
)

roc_obj <- roc(test_data$Satisfaction_Bin, pred_prob)
auc_value <- auc(roc_obj)

cat("\n===== RÉSULTATS DU MODÈLE =====\n")
cat("Accuracy :", round(conf_matrix$overall["Accuracy"], 4), "\n")
cat("Precision:", round(conf_matrix$byClass["Precision"], 4), "\n")
cat("Recall   :", round(conf_matrix$byClass["Recall"], 4), "\n")
cat("F1-Score :", round(conf_matrix$byClass["F1"], 4), "\n")
cat("AUC-ROC  :", round(auc_value, 4), "\n")

# 7.7 Importance des variables
importance_df <- data.frame(
  Variable = names(rf_model$variable.importance),
  Importance = rf_model$variable.importance
) %>% arrange(desc(Importance))

p_importance <- ggplot(importance_df[1:15, ], 
                       aes(x = reorder(Variable, Importance), y = Importance)) +
  geom_col(fill = "steelblue", alpha = 0.8) +
  coord_flip() +
  theme_minimal() +
  ggtitle("Importance des variables (Random Forest)")

ggsave("rf_importance.png", p_importance, width = 8, height = 6, dpi = 300)

cat("\n=== Modélisation terminée ===\n")

# =============================================================================
# 8. INTERPRÉTABILITÉ - SHAP ET LIME
# =============================================================================

# 8.1 Création de l'explicateur DALEX
explainer_rf <- DALEX::explain(
  rf_model,
  data = test_data[1:1000, predictors],
  y = test_data$Satisfaction_Bin[1:1000],
  label = "Random Forest",
  verbose = FALSE
)

# 8.2 Importance par permutation (approximation SHAP)
set.seed(42)
vi <- model_parts(explainer_rf, N = 500)

p_vi <- plot(vi) +
  ggtitle("Importance par permutation (SHAP-like)") +
  theme_minimal()

ggsave("shap_importance.png", p_vi, width = 8, height = 6, dpi = 300)

# 8.3 Partial Dependence Plots (PDP)
pdp_vars <- c("Online_Boarding", "Seat_Comfort", "Entertainment")

for(var in pdp_vars){
  pdp <- model_profile(explainer_rf, variables = var, N = 500)
  p_pdp <- plot(pdp) +
    ggtitle(paste("PDP -", var)) +
    theme_minimal()
  ggsave(paste0("pdp_", var, ".png"), p_pdp, width = 8, height = 6, dpi = 300)
}

# 8.4 Explications locales (LIME-like via break-down)
# Passager satisfait
satisfied_idx <- which(test_data$Satisfaction_Bin == 1)[1]
bd_satisfied <- predict_parts(explainer_rf, 
                               new_observation = test_data[satisfied_idx, predictors],
                               type = "break_down")

p_bd_sat <- plot(bd_satisfied) +
  ggtitle("Explication locale - Passager SATISFAIT") +
  theme_minimal()

ggsave("lime_satisfied.png", p_bd_sat, width = 10, height = 6, dpi = 300)

# Passager insatisfait
dissatisfied_idx <- which(test_data$Satisfaction_Bin == 0)[1]
bd_dissatisfied <- predict_parts(explainer_rf, 
                                  new_observation = test_data[dissatisfied_idx, predictors],
                                  type = "break_down")

p_bd_dis <- plot(bd_dissatisfied) +
  ggtitle("Explication locale - Passager INSATISFAIT") +
  theme_minimal()

ggsave("lime_dissatisfied.png", p_bd_dis, width = 10, height = 6, dpi = 300)

cat("\n=== Interprétabilité terminée ===\n")

# =============================================================================
# 9. ANALYSE COMBINÉE ET EXPORTS
# =============================================================================

# 9.1 Tableau croisé Cluster x Satisfaction
crosstab <- table(df_acp$Cluster_KM, df_acp$Satisfaction)
crosstab_pct <- prop.table(crosstab, margin = 1) * 100

cat("\n--- Répartition satisfaction par cluster (%) ---\n")
print(round(crosstab_pct, 1))

# 9.2 Export des résultats
saveRDS(rf_model, "modele_rf.rds")
saveRDS(res_acp, "resultat_acp.rds")
saveRDS(kmeans_res, "resultat_kmeans.rds")

# 9.3 Matrice de corrélation
cor_matrix <- cor(df_acp[, c("Age", "Flight_Distance", satisfaction_vars,
                              "Departure_Delay", "Arrival_Delay")], 
                  use = "complete.obs")

png("correlation_matrix.png", width = 1000, height = 1000, res = 150)
corrplot(cor_matrix, method = "color", type = "upper",
         addCoef.col = "black", tl.col = "black", tl.srt = 45,
         title = "Matrice de corrélation", mar = c(0,0,1,0))
dev.off()

cat("\n=== TOUS LES TRAITEMENTS TERMINÉS ===\n")
cat("Fichiers générés:\n")
cat("  - acp_*.png (visualisations ACP)\n")
cat("  - cah_dendrogramme.png\n")
cat("  - kmeans_*.png (clusters et silhouette)\n")
cat("  - rf_importance.png\n")
cat("  - shap_importance.png\n")
cat("  - pdp_*.png (Partial Dependence Plots)\n")
cat("  - lime_*.png (explications locales)\n")
cat("  - correlation_matrix.png\n")
cat("  - modele_rf.rds (modèle sauvegardé)\n")
