from run import *
# https://github.com/ggml-org/llama.cpp/discussions/15013 CUDA FA on, Llama 2 7B Q4_0
pp=[5569.56,5560.06,14770.63]
tg=[139.95,161.89,188.96]
profiles['proxy']=([1000/r-5700/b for r,b in zip(tg,[760,936,1008])],1,[pp[i]/[2500,4000,8000][i] for i in [0,0,0,1,1,1,2,2]])
if __name__=='__main__':
 with ProcessPoolExecutor(int(__import__("os").environ.get("PGS_WORKERS", "6"))) as pool,open('proxy.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('scenario seed profile method mean p99 arrivals unfinished'.split())
    w.writerows(pool.map(run,[('S5',k,'proxy',m) for k in C.EVAL_SEEDS[:5] for m in ['PGS (ours)','SAS','JSQ-speed']]))
