

library(lme4)
library(tidyverse)
library(data.table)

# 
phen = fread("data/phenotypes.csv")
truex = fread("data/xlocs.csv")
trueu = fread("data/u.csv")

phen %<>% 
mutate(x0 = 1) %>% 
group_by(group) %>% 
mutate(x1 = truex$V1[group[1]]) %>%
ungroup %>% 
mutate(x2 = x1^2, x3 = x1^3)

lmod = lmer(y ~ 1 + (x1 + x2 + x3|individual), data = phen)

# 
uhat = fitted.values(lmod)
cor(uhat, phen$y)