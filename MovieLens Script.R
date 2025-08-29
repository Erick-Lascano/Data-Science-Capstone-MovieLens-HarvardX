# MovieLens Project Capstone: Predict Movie Ratings
# Objective: The goal of this project is to build a recommendation system
# inspired by the Netflix Prize competition. The model aims to
# accurately predict movie ratings in a validation (holdout)
# set by minimizing the Root Mean Square Error (RMSE).
# This is a script in R format that generates the predicted movie ratings and RMSE score. 
# Author: Erick Lascano
# 

# Install and load required packages
if(!require(tidyverse)) install.packages("tidyverse", repos = "http://cran.us.r-project.org")
if(!require(caret)) install.packages("caret", repos = "http://cran.us.r-project.org")

library(tidyverse)
library(caret)


#  Download and Prepare the Data (starter code)

# Download and unzip the MovieLens 10M dataset
dl <- "ml-10M100K.zip"
if(!file.exists(dl))
  download.file("https://files.grouplens.org/datasets/movielens/ml-10m.zip", dl)

ratings_file <- "ml-10M100K/ratings.dat"
if(!file.exists(ratings_file))
  unzip(dl, ratings_file)

movies_file <- "ml-10M100K/movies.dat"
if(!file.exists(movies_file))
  unzip(dl, movies_file)
ratings <- as.data.frame(str_split(read_lines(ratings_file), fixed("::"), simplify = TRUE),
                         stringsAsFactors = FALSE)
colnames(ratings) <- c("userId", "movieId", "rating", "timestamp")
ratings <- ratings %>%
  mutate(userId = as.integer(userId),
         movieId = as.integer(movieId),
         rating = as.numeric(rating),
         timestamp = as.integer(timestamp))
movies <- as.data.frame(str_split(read_lines(movies_file), fixed("::"), simplify = TRUE),
                        stringsAsFactors = FALSE)
colnames(movies) <- c("movieId", "title", "genres")
movies <- movies %>%
  mutate(movieId = as.integer(movieId))

# Merge ratings and movies
movielens <- left_join(ratings, movies, by = "movieId")

# Split into edx and final holdout test set
set.seed(1)
test_index <- createDataPartition(y = movielens$rating, times = 1, p = 0.1, list = FALSE)
edx <- movielens[-test_index,]
temp <- movielens[test_index,]

# Ensure all movieId and userId in test set are in training set
final_holdout_test <- temp %>% 
  semi_join(edx, by = "movieId") %>%
  semi_join(edx, by = "userId")

removed <- anti_join(temp, final_holdout_test)
edx <- rbind(edx, removed)

# Clean up
rm(dl, ratings, movies, test_index, temp, movielens, removed)

#Split edx into training and test sets

set.seed(1)
edx_index <- createDataPartition(y = edx$rating, times = 1, p = 0.1, list = FALSE)
train_set <- edx[-edx_index, ]
test_set <- edx[edx_index, ]

# Ensure compatibility
test_set <- test_set %>%
  semi_join(train_set, by = "movieId") %>%
  semi_join(train_set, by = "userId")

# RMSE function

RMSE <- function(true_ratings, predicted_ratings) {
  sqrt(mean((true_ratings - predicted_ratings)^2))
}

# Tune Regularization Parameter (Lambda)

mu <- mean(train_set$rating)

lambdas <- seq(0, 10, 0.25)

rmses <- sapply(lambdas, function(lambda) {
  b_i <- train_set %>%
    group_by(movieId) %>%
    summarize(b_i = sum(rating - mu) / (n() + lambda))
  
  b_u <- train_set %>%
    left_join(b_i, by = "movieId") %>%
    group_by(userId) %>%
    summarize(b_u = sum(rating - mu - b_i) / (n() + lambda))
  
  predicted_ratings <- test_set %>%
    left_join(b_i, by = "movieId") %>%
    left_join(b_u, by = "userId") %>%
    mutate(b_i = ifelse(is.na(b_i), 0, b_i),
           b_u = ifelse(is.na(b_u), 0, b_u),
           pred = mu + b_i + b_u) %>%
    pull(pred)
  
  return(RMSE(test_set$rating, predicted_ratings))
})

best_lambda <- lambdas[which.min(rmses)]
best_rmse <- min(rmses)

cat("Best lambda:", best_lambda, "\n")
cat("Best RMSE on edx test set:", best_rmse, "\n")

#Fit Final Model on Full edx Dataset

mu <- mean(edx$rating)

b_i <- edx %>%
  group_by(movieId) %>%
  summarize(b_i = sum(rating - mu) / (n() + best_lambda))

b_u <- edx %>%
  left_join(b_i, by = "movieId") %>%
  group_by(userId) %>%
  summarize(b_u = sum(rating - mu - b_i) / (n() + best_lambda))

# Predict on Final Holdout Test Set and Evaluate RMSE

predicted_ratings_final <- final_holdout_test %>%
  left_join(b_i, by = "movieId") %>%
  left_join(b_u, by = "userId") %>%
  mutate(b_i = ifelse(is.na(b_i), 0, b_i),
         b_u = ifelse(is.na(b_u), 0, b_u),
         pred = mu + b_i + b_u) %>%
  pull(pred)

final_rmse <- RMSE(final_holdout_test$rating, predicted_ratings_final)

cat("Final RMSE on holdout test set:", final_rmse, "\n")

#References:
#Koren, Y. (2009). 
# The BellKor solution to the Netflix Grand Prize. 
#Retrieved from https://www2.seas.gwu.edu/~simhaweb/champalg/cf/papers/KorenBellKor2009.pdf
