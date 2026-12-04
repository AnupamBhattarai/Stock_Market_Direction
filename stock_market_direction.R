# Stock Market Direction: Logistic Regression vs Decision Tree
# Dataset: ISLR2::Smarket

# Loading necessary libraries
library(caret)
library(rpart)
library(rpart.plot)
library(pROC)
library(rms)


# Folder to save the plots, one pdf for each type of plot

dir.create("Plots", showWarnings = FALSE)


# Loading the dataset from ISLR2 library

Dat <- ISLR2::Smarket

dim(Dat)
table(Dat$Year)
table(Dat$Year, Dat$Direction)
summary(Dat)


# Checking for missing values

colSums(is.na(Dat))
table(Dat$Direction, useNA = "always")

Dat <- na.omit(Dat)

Dat$Direction <- factor(Dat$Direction, levels = c("Down", "Up"))


# Class distribution

table(Dat$Direction)

# Convert frequencies into percentages
prop.table(table(Dat$Direction)) * 100


# Visualising the class distribution

pdf("Plots/Class_distribution.pdf")
barplot(table(Dat$Direction),
        xlab = "Market direction",
        ylab = "Frequency",
        main = "Class distribution")
dev.off()

# Distribution of the predictors
# Boxplots of each predictor by Direction, with the Wilcoxon test P value for each box
# All boxplots are saved in one pdf, one plot per page

pdf("Plots/Boxplots.pdf")

# Direction is Up when Today > 0 and Down otherwise, so the cutoff is zero
# This is also why Today is excluded from the models
boxplot(Today ~ Direction, data = Dat, ylab = "Today (% return for current day)")
abline(h = 0)

boxplot(Lag1 ~ Direction, data = Dat, ylab = "Lag1 (% return for previous day)")
legend("top", paste("P", round(wilcox.test(Lag1 ~ Direction, data = Dat)$p.value, 3), sep = "="), bty = "n")

boxplot(Lag2 ~ Direction, data = Dat, ylab = "Lag2 (% return for 2 days previous)")
legend("top", paste("P", round(wilcox.test(Lag2 ~ Direction, data = Dat)$p.value, 3), sep = "="), bty = "n")

boxplot(Lag3 ~ Direction, data = Dat, ylab = "Lag3 (% return for 3 days previous)")
legend("top", paste("P", round(wilcox.test(Lag3 ~ Direction, data = Dat)$p.value, 3), sep = "="), bty = "n")

boxplot(Lag4 ~ Direction, data = Dat, ylab = "Lag4 (% return for 4 days previous)")
legend("top", paste("P", round(wilcox.test(Lag4 ~ Direction, data = Dat)$p.value, 3), sep = "="), bty = "n")

boxplot(Lag5 ~ Direction, data = Dat, ylab = "Lag5 (% return for 5 days previous)")
legend("top", paste("P", round(wilcox.test(Lag5 ~ Direction, data = Dat)$p.value, 3), sep = "="), bty = "n")

boxplot(Volume ~ Direction, data = Dat, ylab = "Volume (number of shares traded in billions)")
legend("top", paste("P", round(wilcox.test(Volume ~ Direction, data = Dat)$p.value, 3), sep = "="), bty = "n")

dev.off()


# Histograms to visualise the data
# All histograms are saved in one pdf, one plot per page

pdf("Plots/Histograms.pdf")

hist(Dat$Lag1, xlab = "Lag1 (% return for previous day)", main = "")
hist(Dat$Lag2, xlab = "Lag2 (% return for 2 days previous)", main = "")
hist(Dat$Lag3, xlab = "Lag3 (% return for 3 days previous)", main = "")
hist(Dat$Lag4, xlab = "Lag4 (% return for 4 days previous)", main = "")
hist(Dat$Lag5, xlab = "Lag5 (% return for 5 days previous)", main = "")
hist(Dat$Volume, xlab = "Volume (daily shares traded in billions)", main = "")

dev.off()


# Correlation between numeric variables
# High correlation between predictors may indicate multicollinearity
# Column 8 is Today, which is only shown here and is not used as a predictor

cor(Dat[, 1:8], use = "pairwise.complete.obs")


# Leave one year out, and predict for it, omit Year in model
# Apparent fit with Year, followed by the fit without Year for a fair comparison

fit <- lrm(Direction ~ Year + Lag1 + Lag2 + Lag3 + Lag4 + Lag5 + Volume,
           data = Dat)
fit

fitNoYear <- lrm(Direction ~ Lag1 + Lag2 + Lag3 + Lag4 + Lag5 + Volume,
                 data = Dat)

lp <- numeric(nrow(Dat))
year <- c(2001, 2002, 2003, 2004, 2005)

for (j in 1:length(year)) {
  idx <- Dat$Year == year[j]
  dat <- Dat[!idx, ]
  dat.x <- Dat[idx, ]
  fitx <- lrm(Direction ~ Lag1 + Lag2 + Lag3 + Lag4 + Lag5 + Volume,
              data = dat)
  lp[idx] <- predict(fitx, newdata = dat.x)
}

Dat$lpO <- predict(fitNoYear, newdata = Dat)
Dat$lpV <- lp

myROC.O <- roc(Dat$Direction, Dat$lpO, levels = c("Down", "Up"),
               direction = "<", quiet = TRUE)

myROC.V <- roc(Dat$Direction, Dat$lpV, levels = c("Down", "Up"),
               direction = "<", quiet = TRUE)

pdf("Plots/ROC_Sample.pdf")
plot(myROC.O, main = "In-sample vs Out-of-sample")
lines(myROC.V, col = 2)
legend("bottomright",
       legend = c("In-sample", "Out-of-sample"),
       col = c(1, 2),
       lwd = 2,
       bty = "n")
dev.off()

auc(myROC.O)
auc(myROC.V)


# Splitting dataset into training (80%) and validation (20%)

set.seed(1040)

id <- createDataPartition(Dat$Direction, p = 0.80, list = FALSE)

Train <- Dat[id, ]
Val <- Dat[-id, ]


# Fitting the models
# Today is excluded because it directly determines the current market direction.

# Logistic Regression

ModGLM <- glm(Direction ~ Year + Lag1 + Lag2 + Lag3 + Lag4 + Lag5 + Volume,
              data = Train,
              family = binomial)

summary(ModGLM)

# Decision Tree

ModTree <- rpart(Direction ~ Year + Lag1 + Lag2 + Lag3 + Lag4 + Lag5 + Volume,
                 data = Train,
                 method = "class")


# Visualising the Decision Tree

pdf("Plots/Decision_Tree.pdf")
rpart.plot(ModTree,
           type = 2,
           extra = 104,
           fallen.leaves = TRUE)
dev.off()


# Testing on validation data (0.5 probability cutoff)

pGLM <- predict(ModGLM, newdata = Val, type = "response")

pTree <- predict(ModTree, newdata = Val, type = "prob")[, "Up"]


# Converting probabilities into predicted classes

predGLM <- factor(ifelse(pGLM >= 0.5, "Up", "Down"),
                  levels = c("Down", "Up"))

predTree <- factor(ifelse(pTree >= 0.5, "Up", "Down"),
                   levels = c("Down", "Up"))

# Checking that both classes are predicted
table(predGLM)
table(predTree)


# Summarize model performance

evaluate <- function(pred, prob, actual, cutoff) {
  
  TN <- sum(pred == "Down" & actual == "Down")
  
  FP <- sum(pred == "Up" & actual == "Down")
  
  FN <- sum(pred == "Down" & actual == "Up")
  
  TP <- sum(pred == "Up" & actual == "Up")
  
  roc.obj <- roc(actual, prob,
                 levels = c("Down", "Up"),
                 direction = "<",
                 quiet = TRUE)
  
  data.frame(
    Cutoff = cutoff,
    TN = TN,
    FP = FP,
    FN = FN,
    TP = TP,
    Accuracy = (TP + TN) / length(actual),
    Sensitivity = TP / (TP + FN),
    Specificity = TN / (TN + FP),
    AUC = as.numeric(auc(roc.obj))
  )
}


# Evaluating Logistic Regression and Decision Tree

ResultsGLM <- evaluate(predGLM, pGLM, Val$Direction, 0.5)

ResultsTree <- evaluate(predTree, pTree, Val$Direction, 0.5)


# Combining results into one comparison table

Results <- rbind(
  Logistic_Regression = ResultsGLM,
  Decision_Tree = ResultsTree
)

print(Results)

# Baseline accuracy of always predicting the majority class
max(prop.table(table(Val$Direction)))


# ROC curves and AUC

rocGLM <- roc(Val$Direction, pGLM,
              levels = c("Down", "Up"),
              direction = "<",
              quiet = TRUE)

rocTree <- roc(Val$Direction, pTree,
               levels = c("Down", "Up"),
               direction = "<",
               quiet = TRUE)

ci.auc(rocGLM)
ci.auc(rocTree)


# Plotting ROC curves

pdf("Plots/ROC_curve.pdf")
plot(rocGLM,
     col = "blue",
     lwd = 2,
     main = "ROC Curves - Validation Data")

plot(rocTree,
     col = "darkgreen",
     lwd = 2,
     add = TRUE)

abline(0, 1, lty = 2, col = "gray")

legend("bottomright",
       legend = c("Logistic Regression", "Decision Tree"),
       col = c("blue", "darkgreen"),
       lwd = 2,
       bty = "n")
dev.off()