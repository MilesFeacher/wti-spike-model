# =============================================================================
# The Refiners: predicting WTI crude oil price spikes
# Master script. Rebuilds the dataset and both models in one run.
#
# Spike = month where the WTI spot price (WTISPLC, monthly average) rises
#         10% or more over the prior month.
# Model = weighted logistic regression on one-month-lagged predictors,
#         8:1 weight on spike months, 0.45 decision threshold,
#         expanding-window walk-forward test from Jul 2021.
#
# Setup (one time):
#   install.packages(c("fredr", "readxl", "dplyr", "ggplot2", "pROC"))
#   Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html
#   Then add FRED_API_KEY=yourkey to ~/.Renviron (usethis::edit_r_environ())
#   so the key never lives in this file.
# =============================================================================

library(fredr)
library(readxl)
library(dplyr)
library(ggplot2)
library(pROC)

fredr_set_key(Sys.getenv("FRED_API_KEY"))

start_date <- as.Date("2006-01-01")

# ---- 1. Pull FRED series as monthly averages --------------------------------
get_monthly <- function(id) {
  fredr(series_id = id, observation_start = start_date,
        frequency = "m", aggregation_method = "avg") |>
    select(date, value) |>
    rename(!!id := value)
}

ids  <- c("WTISPLC", "OVXCLS", "DTWEXBGS", "VIXCLS", "T10Y2Y",
          "INDPRO", "DCOILBRENTEU")
fred <- Reduce(function(a, b) full_join(a, b, by = "date"),
               lapply(ids, get_monthly)) |>
  rename(DXY = DTWEXBGS)   # broad trade-weighted dollar index used as the dollar measure

# ---- 2. Geopolitical Risk Index (Caldara & Iacoviello), historical GPRH ----
gpr_url  <- "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls"
gpr_file <- tempfile(fileext = ".xls")
download.file(gpr_url, gpr_file, mode = "wb")
gpr <- read_excel(gpr_file) |>
  transmute(date = as.Date(month), GPRH)

# ---- 3. Build the modeling dataset ------------------------------------------
df <- fred |>
  inner_join(gpr, by = "date") |>
  arrange(date) |>
  mutate(
    ret        = (WTISPLC / lag(WTISPLC) - 1) * 100,
    spike      = as.integer(ret >= 10),
    ovx_l1     = lag(OVXCLS),
    dxy_l1     = lag(DXY),
    gpr_l1     = lag(GPRH),
    wti_ret_l1 = lag(ret)          # new in Dec 2026: last month's WTI move
  ) |>
  filter(date >= as.Date("2007-07-01"), !is.na(WTISPLC))

write.csv(df, "wti_spike_dataset.csv", row.names = FALSE)
cat("Rows:", nrow(df), " Spikes:", sum(df$spike), "\n")

# ---- 4. Walk-forward test ---------------------------------------------------
# For each test month, fit on every earlier month only, then predict.
walk_forward <- function(formula, test_start = as.Date("2021-07-01"),
                         weight = 8, threshold = 0.45) {
  test_rows <- which(df$date >= test_start)
  probs <- sapply(test_rows, function(i) {
    train <- df[1:(i - 1), ]
    w     <- ifelse(train$spike == 1, weight, 1)
    fit   <- suppressWarnings(glm(formula, data = train,
                                  family = binomial, weights = w))
    predict(fit, newdata = df[i, ], type = "response")
  })
  out <- df[test_rows, c("date", "ret", "spike")]
  out$prob <- probs
  out$flag <- as.integer(out$prob >= threshold)
  out
}

score <- function(o) {
  tp <- sum(o$flag == 1 & o$spike == 1); fp <- sum(o$flag == 1 & o$spike == 0)
  fn <- sum(o$flag == 0 & o$spike == 1)
  data.frame(spikes_caught = tp, missed = fn, false_alarms = fp,
             recall    = round(tp / (tp + fn), 2),
             precision = round(tp / (tp + fp), 2),
             auc       = round(as.numeric(auc(o$spike, o$prob, quiet = TRUE)), 3))
}

f_base <- spike ~ ovx_l1 + dxy_l1 + gpr_l1
f_new  <- spike ~ ovx_l1 + dxy_l1 + gpr_l1 + wti_ret_l1

wf_base <- walk_forward(f_base)
wf_new  <- walk_forward(f_new)

print(rbind(cbind(model = "Original (OVX, DXY, GPR)", score(wf_base)),
            cbind(model = "Updated (+ last month's WTI move)", score(wf_new))))

# ---- 5. Chart: walk-forward probabilities -----------------------------------
plot_df <- rbind(
  transform(wf_base, model = "Original"),
  transform(wf_new,  model = "Updated")
)
ggplot(plot_df, aes(date, prob, colour = model)) +
  geom_line(linewidth = 0.8) +
  geom_hline(yintercept = 0.45, linetype = "dashed") +
  geom_point(data = subset(plot_df, spike == 1 & model == "Updated"),
             aes(date, prob), colour = "black", size = 2) +
  labs(title = "Walk-forward spike probability",
       subtitle = "Dashed line = 0.45 threshold; black dots = actual spike months",
       x = NULL, y = "Probability of a 10%+ spike", colour = NULL) +
  theme_minimal()
ggsave("walk_forward.png", width = 9, height = 4.5, dpi = 150)
