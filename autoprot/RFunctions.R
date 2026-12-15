# Script Name: RFunctions.R
# Description: This script contains the R functions that are called from the Python script.
# Author: Wignand Mühlhäuser, Julian Bender <julian.bender@uni-wuerzburg.de>

# First install pak with the standard installation routine
if (!require("pak", character.only = TRUE))
{
  install.packages("pak", dep = TRUE, repos = c('https://ftp.fau.de/cran/', 'https://cloud.r-project.org'))
  if (!require("pak", character.only = TRUE)) stop("Package not found")
}

# Collect all required packages as vectors and install with pak
# see https://pak.r-lib.org/dev/reference/get-started.html
CRAN_packages <- c("rrcovNA", "tidyverse", "tmvtnorm", "devtools")
BC_packages <- c("limma", "vsn", "RankProd", "pcaMethods", "impute", "SummarizedExperiment")
github_packages <- c("github::kreutz-lab/DIMAR")

# check if the packages are already installed and install them if not
installedPackages <- rownames(installed.packages())
for (package in c(github_packages, CRAN_packages, BC_packages)) {
if (grepl("::", package)) {
    # extract the package name from the string (e.g. github::kreutz-lab/DIMAR -> DIMAR)
    packagename <- strsplit(strsplit(package, "::")[[1]][2], "/")[[1]][2]
  } else {
    packagename <- package
  }

  if (package %in% installedPackages) {
    require(packagename, character.only = TRUE)
  }
  else {
    pak::pkg_install(package)
    require(packagename, character.only = TRUE)
  }
}

# read the args coming form Python
args <- commandArgs(trailingOnly = TRUE)

# The functest argument only executes the installation tests and is
# called e.g. during the checkRinstall routine in Python
if (args[1] == 'functest') {
  quit()
}

# RFunctions is called with at least three arguments
func <- args[1]
input <- args[2]
output <- args[3]
# args[4]
# limma:  design/kind of test for limma
# rankProd: class labels of the samples, optionally followed by '#<method>'
#           where method is 'product' or 'sum' (missing means 'sum')
# DIMA:   list of column headers for comparison of t statistic (joined with ,)
# args[5]
# limma:  location of design file for limma
# DIMA:   methods to use for imputations benchmark
# args[6]
# limma: Comparison strings for contrast calculation
# DIMA:   npat -> number of patterns to simulate
# args[7]
# DIMA:   Performance Metric to use for selection of best algorithm
# args[8]
# DIMA:   min_values_for_imputation -> minimum number of non-missing values in a row to perform imputation

## READ DATA
# Data for processing is written to file from Python and
# read here for R processing

# Read just the first line of the file
header_line <- readLines(input, n = 1)
# Split by the delimiter (change sep if needed)
original_names <- strsplit(header_line, '\t')[[1]]
# read the data file
df <- read.table(input, sep = '\t', header = TRUE)
# set the row names of the df to the UID columns
rownames(df) <- df$UID
# remove the column UID from the df and save as new var dfv
dfv <- df[, -which(names(df) %in% c("UID"))]
# check if the column names of the data frame are the same as the original names
changed_cols <- original_names != colnames(df)
# print the original names and the changed column names
if (any(changed_cols)) {
  print("Column names have changed:")
  print(paste("Original names:", original_names[changed_cols]))
  print(paste("Changed names:", colnames(df)[changed_cols]))
}

## FUNCTIONS
# Data driven imputation selection DIMA
dimaFunction <- function(dfv) {

  # This function performs optimal imputation on a given matrix using a specified method.
  # The imputation is only performed on the rows with less than `min_values_for_imputation` non-missing values.
  # @param mtx The matrix on which the imputation is to be performed.
  # @param method The imputation method to be used.
  # @param min_values_for_imputation The minimum number of non-missing values in a row to perform imputation.
  # @return A list containing the imputed matrix and the method used.
  dimarDoOptimalImputation <- function(mtx, method, min_values_for_imputation) {
    m <- 1
    mtx_copy <- mtx  # Create a copy of the original matrix

    # Identify the rows to impute based on the number of non-missing values
    rows_to_impute <- which(rowSums(!is.na(mtx)) >= min_values_for_imputation)

    eval(parse(text = paste('require(', DIMAR::dimarGetLib(method[m]), ')')))
    Imp <- DIMAR::dimarDoImputationsR(mtx[rows_to_impute,], method[m], DIMAR::dimarGetLib(method[m]))

    # Replace the corresponding rows in the original matrix with the imputed rows
    mtx_copy[rows_to_impute,] <- Imp[, 1:ncol(mtx)]

    print(paste('Imputation of input data with algorithm', method[m], 'is performed.'))

    Imp <- list(Imputation = mtx_copy, method = method[m])
    return(Imp)
  }

  # default args
  methods <- strsplit(x = args[5], split = ',')[[1]]
  npat <- args[6]
  group <- strsplit(x = args[4], split = ',')[[1]]
  performanceMetric <- args[7]
  min_values_for_imputation <- args[8]

  mtx <- as.matrix(dfv)

  if (!group[1] == 'cluster') {
    groupidx <- rep(0L, ncol(mtx))
    groupidx[grepl(group[1], colnames(mtx))] <- 1
    groupidx[grepl(group[2], colnames(mtx))] <- 2
    group <- groupidx
  }
  mtx <- DIMAR::dimarMatrixPreparation(mtx, nacut = 2)
  # print the number of missing values
  glue::glue('Number of missing values: {sum(is.na(mtx))}')

  # Learn the pattern of missing values in the matrix using DIMAR's dimarLearnPattern function.
  # @param mtx A matrix with missing values.
  # @return A vector of coefficients that represent the pattern of missing values in the matrix.
  coef <- DIMAR::dimarLearnPattern(mtx)

  # This function uses the learned pattern of missing values to construct a reference data set.
  # @param mtx A matrix with missing values.
  # @return A reference data set.
  ref <- DIMAR::dimarConstructReferenceData(mtx)

  # This function uses the learned pattern and the reference data set to assign the pattern to the data set.
  # @param ref The reference data set.
  # @param coef The learned pattern of missing values.
  # @param mtx The matrix with missing values.
  # @param npat The number of patterns to simulate.
  # @return A matrix with the pattern of missing values assigned.
  sim <- DIMAR::dimarAssignPattern(ref, coef, mtx, npat)

  # Perform imputations on the simulated data using the specified methods.
  # The DIMAR::dimarDoImputations function takes the simulated data and the methods as input.
  # @param sim The simulated data.
  # @param methods The methods to use for imputation.
  # @return A list of imputed data sets.
  Imputations <- DIMAR::dimarDoImputations(sim, methods)

  # Evaluate the performance of the imputations.
  # The function takes the imputed data sets, the reference data set, the simulated data, the performance metric,
  # a boolean indicating whether to use parallel processing, and the column labels for the t-test as input.
  # @description Evaluates performance of imputation algorithms.
  # @return Data frame containing the following performance measures for
  # each imputation method: Deviation, RMSE, RSR, p-Value_F-test, Accuracy, PCC, and in case
  # of RMSEttest=TRUE the RMSE t-test result
  # @param Imputations Imputed data set(s)
  # @param ref Reference data
  # @param sim Simulated patterns of MVs
  # @param performanceMetric Performance measure which should serve as rank criterion
  # @param RMSEttest flag if RMSE of ttest should be calculated
  # @param group indices for ttest
  Performance <- DIMAR::dimarEvaluatePerformance(Imputations, ref, sim, performanceMetric, TRUE, group)

  # Perform the optimal imputation on the original data.
  # The function takes the original data and the row names of the performance data frame as input.
  # @param mtx The original data.
  # @param method Optimal imputation method. Here the the row names of the performance data frame (i.e. all tested methods) are used.
  # @return The optimally imputed data set.
  Imp <- dimarDoOptimalImputation(mtx, rownames(Performance), min_values_for_imputation)

  dfv <- as.data.frame(Imp)
  dfv$UID <- rownames(dfv)
  write.table(dfv, output, sep = '\t')
  write.table(Performance, paste(str_sub(output, end = -5), '_performance.csv', sep = ""), sep = '\t')
}

# sequential imputation from rrcovNA
impSeqFunction <- function(dfv) {
  dfv <- as.data.frame(impSeq(dfv))
  dfv$UID <- rownames(dfv)
  write.table(dfv, output, sep = '\t')
}

# Linear Models Analysis with limma
limmaFunction <- function(dfv) {

  # the design is supplied during call
  design <- args[4]
  # two sample LIMMA
  if (design == "twoSample") {
    design <- read.table(args[5], sep = '\t', header = TRUE)
  }
  else if (design == "custom") {
    design <- read.table(args[5], sep = '\t', header = TRUE)
  }
  else {
    # Calculation of mean and STDERR of data points
    coef <- rep(1, ncol(dfv))
    design <- data.frame(coef)
    print(design)
  }

  # Test if the matrix is full rank
  if (is.fullrank(design) == FALSE) {
    glue::glue('Matrix is not full rank!')
    glue::glue('The following coefficients cannot be estimated:')
    print(nonEstimable(design))
  }

  # Fit linear model for each protein
  fit <- lmFit(dfv, design)

  if (args[6] != "") {
    glue::glue(args[6])
    contrast <- limma::makeContrasts(contrasts = args[6], levels = design)
    fit2 <- limma::contrasts.fit(fit, contrast)
    eb <- eBayes(fit2)

    # Extract a table of the top-ranked genes from a linear model fit.
    res <- topTable(eb, coef = args[6], number = Inf, confint = TRUE)
  }
  else {
    # Compute moderated t-statistics, moderated F-statistic, and log-odds
    # of differential expression by empirical Bayes moderation of the standard
    # errors towards a global value.
    eb <- eBayes(fit)

    # Extract a table of the top-ranked genes from a linear model fit.
    res <- topTable(eb, coef = "coef", number = Inf, confint = TRUE)
  }

  # add back the UID column from the row index
  res$UID <- rownames(res)
  # write out the table
  write.table(res, output, sep = '\t')
}

quantileNorm <- function(dfv) {
  dfv <- normalizeBetweenArrays(dfv, method = "quantile")
  dfv <- as.data.frame(dfv)
  dfv$UID <- rownames(dfv)
  write.table(dfv, output, sep = '\t')
}

vsnNorm <- function(dfv) {
  dfv <- limma::normalizeVSN(dfv)
  dfv <- as.data.frame(dfv)
  dfv$UID <- rownames(dfv)
  write.table(dfv, output, sep = '\t')
}

cyclicLOESS <- function(dfv) {
  dfv <- normalizeCyclicLoess(dfv)
  dfv <- as.data.frame(dfv)
  dfv$UID <- rownames(dfv)
  write.table(dfv, output, sep = '\t')
}

rankprod <- function(dfv) {
  # args[4] carries the class labels of the samples, optionally followed by a
  # '#' + method suffix, e.g. '0,1,1#product' or '0,1,1#sum'.
  # The method selects RankProd's calculateProduct argument:
  #   'product' -> calculateProduct = TRUE  (geometric mean rank, column "RP")
  #   'sum'     -> calculateProduct = FALSE (arithmetic mean rank, column "RS")
  # If the suffix is missing, the historical 'sum' behavior is preserved.
  label_arg <- args[4]
  method <- "sum"
  if (grepl("#", label_arg, fixed = TRUE)) {
    parts <- strsplit(label_arg, "#", fixed = TRUE)[[1]]
    if (length(parts) != 2) {
      stop("rankProd: malformed class label argument '", label_arg,
           "'. Expected '<labels>#<method>' with method 'product' or 'sum'.")
    }
    label_arg <- parts[1]
    method <- tolower(trimws(parts[2]))
    if (method == "") method <- "sum"
  }
  if (!method %in% c("product", "sum")) {
    stop("rankProd: unknown method '", method, "'. Use 'product' or 'sum'.")
  }
  calculateProduct <- method == "product"

  data.cl.sub <- trimws(unlist(strsplit(x = label_arg, split = ',', fixed = TRUE)))
  data.origin.sub <- rep(1, NCOL(dfv))
  data.sub <- as.matrix(dfv)

  RP.out <- RP.advance(data.sub, data.cl.sub, data.origin.sub, logged = TRUE,
                       na.rm = TRUE, gene.names = df$`UID`, plot = FALSE,
                       calculateProduct = calculateProduct,
                       rand = 1337)

  # RP.advance returns $RSs for calculateProduct=FALSE and $RPs otherwise;
  # the package performs its own internal rank capping in product mode.
  stat <- if (calculateProduct) RP.out$RPs[, 2] else RP.out$RSs[, 2]
  stat_name <- if (calculateProduct) "RP" else "RS"
  logFC <- RP.out$AveFC
  pval <- RP.out$pval
  pfp <- RP.out$pfp

  res <- data.frame(stat, logFC, pval, pfp)
  res$UID <- rownames(res)

  colnames(res) <- c(stat_name, "logFC", "PValue_class1<class2", "PValue_class1>class2",
                     "adj.P.Val_class1<class2", "adj.P.Val_class1>class2", "UID")
  write.table(res, output, sep = '\t')
}

## SWITCH
# this witch directs the programme flow to one of the target functions depending
# on which statement is provided from within Python
result <- switch(
  func,
  "dima" = dimaFunction(dfv),
  "impSeq" = impSeqFunction(dfv),
  "limma" = limmaFunction(dfv),
  "quantile" = quantileNorm(dfv),
  "vsn" = vsnNorm(dfv),
  "cloess" = cyclicLOESS(dfv),
  "rankProd" = rankprod(dfv)
)
