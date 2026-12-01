
# Stock Market Direction: Logistic Regression vs Decision Tree
# Dataset: ISLR2::Smarket

# Loading necessary libraries
library(caret)
library(rpart)
library(rpart.plot)
library(pROC)
library(rms)


# Loading the dataset from ISLR2 library

Dat <- ISLR2::Smarket

dim(Dat)
table(Dat$Year)
table(Dat$Year,Dat$Direction)
summary(Dat)


# Checking for missing values

table(Dat$Direction, useNA = "always")

Dat <- na.omit(Dat)

Dat$Direction <- factor(Dat$Direction, levels = c("Down", "Up"))


# Class distribution

table(Dat$Direction)

# Convert frequencies into percentages
prop.table(table(Dat$Direction)) * 100


# Visualising the class distribution

barplot(table(Dat$Direction),
        xlab = "Market direction",
        ylab = "Frequency",
        main = "Class distribution")

boxplot(Today~Direction, data=Dat)$stat
abline(h=0) # why did we use cutoff zero

# Distribution of the predictors
# Histograms to visualise the data

png("Boxplot.png",width=700)
par(mfrow = c(3, 2))

#report P value for each box
boxplot(Lag1~Direction, data=Dat ,ylab = "Lag1 (% return for previous day)", cex.lab=0.8)$stat #statistically significant
legend("top",paste("P",round(wilcox.test(Lag1~Direction, data=Dat)$p.value,3),sep="="),bty="n")
boxplot(Lag2~Direction, data=Dat ,ylab = "Lag2 (% return for previous day)",cex.lab=0.8)
legend("top",paste("P",round(wilcox.test(Lag2~Direction, data=Dat)$p.value,3),sep="="),bty="n")
boxplot(Lag3~Direction, data=Dat ,ylab = "Lag3 (% return for previous day)",cex.lab=0.8)
legend("top",paste("P",round(wilcox.test(Lag3~Direction, data=Dat)$p.value,3),sep="="),bty="n")
boxplot(Lag4~Direction, data=Dat ,ylab = "Lag4 (% return for previous day)",cex.lab=0.8)
legend("top",paste("P",round(wilcox.test(Lag4~Direction, data=Dat)$p.value,3),sep="="),bty="n")
boxplot(Lag5~Direction, data=Dat ,ylab = "Lag5 (% return for previous day)",cex.lab=0.8)
legend("top",paste("P",round(wilcox.test(Lag5~Direction, data=Dat)$p.value,3),sep="="),bty="n")
boxplot(Volume~Direction, data=Dat ,ylab = "Volume (number of shares traded in billions)",cex.lab=0.8)
legend("top",paste("P",round(wilcox.test(Volume~Direction, data=Dat)$p.value,3),sep="="),bty="n")
dev.off()


par(mfrow = c(3, 2))

hist(Dat$Lag1, xlab = "Lag1 (% return for previous day)", main = "")
hist(Dat$Lag2, xlab = "Lag2 (% return for 2 days previous)", main = "")
hist(Dat$Lag3, xlab = "Lag3 (% return for 3 days previous)", main = "")
hist(Dat$Lag4, xlab = "Lag4 (% return for 4 days previous)", main = "")
hist(Dat$Lag5, xlab = "Lag5 (% return for 5 days previous)", main = "")
hist(Dat$Volume, xlab = "Volume (daily shares traded in billions)", main = "")

par(mfrow = c(1, 1))


# Correlation between numeric variables
# High correlation between predictors may indicate multicollinearity

cor(Dat[, 1:8], use = "pairwise.complete.obs")


# Splitting dataset into training (80%) and validation (20%)

set.seed(1040)

# exercise: leave one year, and predict for it, omit Year in model
fit <- lrm(Direction ~ Year + Lag1 + Lag2 + Lag3 + Lag4 + Lag5 + Volume,
              data = Dat)
fit

lp <- c()
year <- c(2001,2002,2003,2004,2005)
for (j in 1:length(year)){
  dat <- Dat[!Dat$Year%in%year[j],]
  dat.x <- Dat[Dat$Year%in%year[j],]
  fitx <- lrm(Direction ~ Lag1 + Lag2 + Lag3 + Lag4 + Lag5 + Volume,
             data = dat)
  lpx<- predict(fitx,newdata=dat.x)
  lp <- c(lp,lpx)
}
Dat$lpO <- predict(fit,newdata=Dat)
Dat$lpV <- lp


myROC.O <- roc(Dat$Direction, Dat$lpO)

myROC.V <- roc(Dat$Direction, Dat$lpV)

plot(myROC.O)
lines(myROC.V, col=2)



id <- createDataPartition(Dat$Direction, p = 0.80, list = FALSE)

Train <- Dat[id, ]
Val <- Dat[-id, ]


ModGLM <- glm(Direction ~ Year + Lag1 + Lag2 + Lag3 + Lag4 + Lag5 + Volume,
              data = Train,
              family = binomial)
# Fitting the models
# Today is excluded because it directly determines the current market direction.

# Logistic Regression

ModGLM <- glm(Direction ~ Year + Lag1 + Lag2 + Lag3 + Lag4 + Lag5 + Volume,
              data = Train,
              family = binomial)

summary(ModGLM)

# Decision Tree

ModTree <- rpart(Direction ~ Lag1 + Lag2 + Lag3 + Lag4 + Lag5 + Volume,
                 data = Train,
                 method = "class")


# Visualising the Decision Tree

rpart.plot(ModTree,
           type = 2,
           extra = 104,
           fallen.leaves = TRUE)


# Testing on validation data (0.5 probability cutoff)

pGLM <- predict(ModGLM, newdata = Val, type = "response")

pTree <- predict(ModTree, newdata = Val, type = "prob")[, "Up"]


# Converting probabilities into predicted classes

predGLM <- factor(ifelse(pGLM >= 0.5, "Up", "Down"),
                  levels = c("Down", "Up"))

predTree <- factor(ifelse(pTree >= 0.5, "Up", "Down"),
                   levels = c("Down", "Up"))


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


# ROC curves and AUC

rocGLM <- roc(Val$Direction, pGLM,
              levels = c("Down", "Up"),
              direction = "<",
              quiet = TRUE)

rocTree <- roc(Val$Direction, pTree,
               levels = c("Down", "Up"),
               direction = "<",
               quiet = TRUE)


# Plotting ROC curves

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
