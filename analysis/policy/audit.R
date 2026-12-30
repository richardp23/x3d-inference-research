# From this directory, run Rscript --vanilla audit.R.
invisible(Sys.setlocale("LC_COLLATE", "C"))
library(rpart)
d <- read.csv("observations.csv", colClasses = c(output_hash = "character"))
test <- jsonlite::read_json("splits.json", simplifyVector = TRUE)$held_out_seq_len
lengths <- c(8,12,24,48,64,65,96,128,192,256,384,512)
stopifnot(identical(as.numeric(test),c(64,65,192)), nrow(d)==8640, !anyNA(d),
          all(d$engine=="patched"), all(is.finite(d$latency_ms) & d$latency_ms>0),
          all(d$l3_mib==ifelse(d$ccd=="V",96,32)), all(d$ccd %in% c("F","V")),
          all(d$cores %in% c(1,2,4,8)), all(d$requests %in% c(2,4,8)),
          all(d$seq_len %in% lengths), all(d$rep %in% 0:2),
          all(d$microbatch %in% c(1,2,4,8) & d$microbatch <= d$requests),
          all(d$strategy!="fused" | d$microbatch==d$requests),
          all(d$window==c(fused=0,full_mb=0,win6=6,win12=12)[d$strategy]),
          all(grepl("^[[:xdigit:]]{16}$",d$output_hash)))
d$action <- paste(d$strategy, d$microbatch, sep="_")
keys <- c("cores","requests","seq_len","ccd")
cell <- c(keys,"action")
stopifnot(!anyDuplicated(d[c(cell,"rep")]), nrow(unique(d[c(cell,"output_hash")]))==2880)
hashes <- aggregate(output_hash~requests+seq_len,d,function(z) length(unique(z)))
names(hashes)[3] <- "distinct_first_hashes"
write.csv(hashes,"hash_check.csv",row.names=FALSE)
stopifnot(sum(hashes$distinct_first_hashes>1)==7)
d$cache <- as.integer(d$ccd=="V")
d$logseq <- log2(d$seq_len)
d$ms <- d$latency_ms
med <- aggregate(ms~cores+requests+seq_len+ccd+action+strategy+microbatch+cache+logseq,d,median)
stopifnot(nrow(med)==2880)
gm <- function(x) exp(mean(log(x)))
group <- function(x,cols=keys) split(x,interaction(x[cols],drop=TRUE))
bind <- function(x,f) do.call(rbind,lapply(x,f))
replay <- function(m,hold) {
  tr <- m[!m$seq_len %in% hold,]
  te <- m[m$seq_len %in% hold,]
  tr <- tr[order(tr$cores,tr$requests,tr$seq_len,tr$ccd,tr$ms,tr$action),]
  winners <- tr[!duplicated(tr[keys]),]
  model <- rpart(action~cache+cores+requests+logseq, data=winners,method="class",
                 control=rpart.control(maxdepth=5,minbucket=4,cp=.001,xval=0))
  reg <- rpart(log(ms)~cache+cores+requests+logseq+strategy+microbatch,data=tr,method="anova",
               control=rpart.control(maxdepth=8,minbucket=8,cp=.0001,xval=0))
  choices <- c("fused",paste0(rep(c("full_mb","win6","win12"),each=4),"_",c(1,2,4,8)))
  capped <- function(z,k) {
    s <- sub("_[0-9]+$","",k)
    if(k=="fused") return(z$strategy=="fused")
    z$strategy==s & z$microbatch==pmin(z$requests,as.numeric(sub(".*_","",k)))
  }
  best <- function(x,fn) choices[which.min(sapply(choices,function(k) fn(x$ms[capped(x,k)])))]
  fixed <- best(tr,mean)
  logfixed <- best(tr,gm)
  # Exploratory alternative: one threshold for switching from fused to full_mb_1.
  b <- tr[tr$strategy=="fused",]
  f <- tr[tr$action=="full_mb_1",]
  stopifnot(all(vapply(keys,function(k) identical(b[[k]],f[[k]]),logical(1))))
  grid <- c(sort(unique(tr$seq_len)),Inf)
  threshold <- grid[which.min(sapply(grid,function(t) gm(ifelse(b$seq_len>=t,f$ms,b$ms))))]
  te$pred <- predict(reg,te)
  rows <- bind(group(te),function(z) {
    x <- z[order(z$action),]
    h <- tr[tr$ccd==x$ccd[1] & tr$requests==x$requests[1],]
    mu <- tapply(h$ms,h$action,mean)
    p <- predict(model,x[1,],type="prob")[1,]
    ok <- intersect(names(p),x$action)
    i <- match(ok[which.max(p[ok])],x$action)
    j <- which.min(x$pred)
    data.frame(x[1,keys],fused=x$ms[x$strategy=="fused"],fixed=x$ms[capped(x,fixed)],
               logfixed=x$ms[capped(x,logfixed)],threshold=x$ms[capped(x,if(x$seq_len[1]>=threshold) "full_mb_1" else "fused")],
               heuristic=x$ms[x$action==names(which.min(mu))],regression=x$ms[j],tree=x$ms[i],
               oracle=min(x$ms),reg_action=x$action[j],tree_action=x$action[i],
               tree_pred=x$pred[i],reg_pred=x$pred[j],reg_ties=sum(x$pred==x$pred[j]))
  })
  o <- bind(group(rows,keys[1:3]),function(z) {
    x <- z[order(z$ccd),]
    i <- which.min(x$tree_pred)
    j <- which.min(x$reg_pred)
    data.frame(x,joint_tree=x$tree[i],joint_reg=x$regression[j],joint_oracle=min(x$oracle),
               joint_tree_action=paste(x$ccd[i],x$tree_action[i]),joint_reg_action=paste(x$ccd[j],x$reg_action[j]),
               tree_tie=x$tree_pred[1]==x$tree_pred[2],always_F_tree=x$tree[1],always_V_tree=x$tree[2],
               always_F_fused=x$fused[1],threshold_start=threshold,logfixed_action=logfixed)
  })
  o[do.call(order,o[keys]),]
}
metrics <- function(x,policies) bind(policies,function(k) {
  rel <- x[[k]]/x$fused
  r <- 100*(x[[k]]/if(startsWith(k,"joint")||startsWith(k,"always")) x$joint_oracle else x$oracle)-100
  data.frame(policy=k,n=nrow(x),mean_ms=mean(x[[k]]),geomean_speedup=1/gm(rel),
             mean_regret_pct=mean(r),p95_regret_pct=unname(quantile(r,.95)),worst_regression_pct=100*(max(rel)-1),
             wins=sum(rel<1),equal=sum(rel==1),losses=sum(rel>1))
})
o <- replay(med,test)
ref <- read.csv("predictions.csv")
ref <- ref[do.call(order,ref[keys]),setdiff(names(ref),"category")]
expected <- read.csv("metrics.csv")
pol <- c(expected$policy,"always_F_fused","always_F_tree","always_V_tree","logfixed","threshold")
summary_table <- metrics(o,pol)
check <- function(a,b) {
  for(k in names(b)) if(!isTRUE(all.equal(a[[k]],b[[k]],tolerance=1e-10,check.attributes=FALSE))) stop(k)
}
check(o,ref)
check(head(summary_table,nrow(expected)),expected)
stopifnot(nrow(o)==72,all(o$tree_tie),all(o$joint_tree==o$always_F_tree))
write.csv(o,"replayed.csv",row.names=FALSE)
write.csv(summary_table,"comparators.csv",row.names=FALSE)
print(summary_table,digits=5)
print(unique(o[c("threshold_start","logfixed_action","reg_ties")]))
print(metrics(subset(o,ccd=="F"),"joint_tree"))
# Sensitivity analyses refit on each replicate index and on each leave-length-out fold.
sens <- c("tree","joint_tree","heuristic","threshold","always_F_fused")
repcheck <- bind(0:2,function(j) data.frame(rep=j,metrics(replay(d[d$rep==j,],test),sens)))
write.csv(repcheck,"repeat_sensitivity.csv",row.names=FALSE)
folds <- bind(lengths,function(l) replay(med,l))
bylen <- bind(lengths,function(l) data.frame(length=l,metrics(folds[folds$seq_len==l,],sens)))
write.csv(bylen,"length_sensitivity.csv",row.names=FALSE)
print(metrics(folds,sens))
print(subset(repcheck,policy=="joint_tree"))
print(metrics(subset(o,seq_len!=192),c("tree","joint_tree")))
write.csv(folds,"fold_predictions.csv",row.names=FALSE)
write.csv(metrics(folds,sens),"fold_summary.csv",row.names=FALSE)
print(folds[which.max(folds$joint_tree/folds$fused),])
# Conservative sensitivity removes every request-length group with multiple first hashes.
clean <- merge(med,subset(hashes,distinct_first_hashes==1),by=c("requests","seq_len"))
z <- replay(clean,test)
print(metrics(z,sens))
write.csv(metrics(z,sens),"hash_filtered.csv",row.names=FALSE)
stopifnot(all(folds$tree_tie), nrow(z)==72)
# Assumed per-switch additive cost, not a measured transfer overhead.
cost <- uniroot(function(v) gm(o$fused/(o$joint_tree + v*(o$ccd=="V")))-1,c(0,150))$root
cat("Break-even cost per V->F switch vs starting fused (ms):",cost,"\n")
# Each dot is a maximum over 24 starting-CCD comparisons in a separate fold.
draw <- function() {
  par(mar=c(4,4.5,1,0.7),las=1,family="sans",cex=0.9)
  plot(1:12,rep(0,12),type="n",axes=FALSE,xlim=c(.5,12.5),ylim=c(-1,36),
       xlab="Omitted length (tokens per request, categorical)",ylab="Worst regression (%)")
  abline(h=seq(0,35,5),col="#dbe2e6")
  axis(1,at=1:12,labels=lengths,tick=FALSE)
  axis(2,at=seq(0,35,5),tick=FALSE)
  cols <- c("#184b76","#ac4923")
  for(i in 1:2) {
    idx <- bylen$policy==c("joint_tree","threshold")[i]
    at <- seq_along(lengths)+(i-1.5)*.21
    segments(at,0,at,bylen$worst_regression_pct[idx],col=cols[i],lwd=1.5)
    points(at,bylen$worst_regression_pct[idx],pch=c(16,17)[i],col=cols[i])
  }
  legend("topright",legend=c("Joint tree","Training-tuned threshold"),pch=c(16,17),col=cols,bty="n")
}
pdf("folds.pdf",width=7,height=3.55,useDingbats=FALSE)
draw()
invisible(dev.off())
png("folds.png",width=2100,height=1065,res=300)
draw()
invisible(dev.off())

