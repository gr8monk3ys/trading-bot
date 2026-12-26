"""The real app with a made-up account behind it: argv root, port."""
import sys, os, random, datetime as dt, types
root,port=sys.argv[1],int(sys.argv[2]); os.chdir(root); sys.path.insert(0,root)
os.environ['DASHBOARD_TOKEN']='sample'
import web.app as w
from engine.trade_history import TradeHistory, MemoryStore, TradeRecord
from contextlib import asynccontextmanager
r=random.Random(11); h=TradeHistory(MemoryStore()); now=dt.datetime.now().replace(minute=5,second=0,microsecond=0)
P={'SPY':(612,'MomentumStrategy'),'QQQ':(530,'SwingRSI'),'IWM':(231,'MomentumStrategy'),'EFA':(84,'SwingRSI'),'TLT':(91,'MomentumStrategy')}
for d in range(88,0,-1):
    for _ in range(r.choice([0,0,1,1,2])):
        s=r.choice(list(P)); base,st=P[s]; q=r.choice([5,8,10,14,20]); e=base*(1+r.uniform(-.06,.04)); x=e*(1+r.gauss(.0012,.014)); side=r.choice(['long','long','long','short'])
        t=now-dt.timedelta(days=d,hours=r.randint(0,5)); pnl=(x-e)*q*(1 if side=='long' else -1)
        h.record(TradeRecord(s,st,side,t-dt.timedelta(days=r.randint(1,6)),t,round(e,2),round(x,2),q,round(pnl,2),pnl/(e*q)))
N=types.SimpleNamespace
class B:
    async def get_account(s): return N(equity='102418.66',last_equity='101897.20',cash='1204.31',buying_power='1204.31',portfolio_value='102418.66')
    async def get_positions(s): return [N(symbol='SPY',qty='158',side='long',avg_entry_price='604.12',current_price='612.88',market_value='96835.04',unrealized_pl='1384.08',unrealized_plpc='0.0145'),N(symbol='EFA',qty='40',side='long',avg_entry_price='85.10',current_price='84.02',market_value='3360.80',unrealized_pl='-43.20',unrealized_plpc='-0.0127')]
    async def get_market_status(s): return {'is_open':True,'next_open':None,'next_close':dt.datetime.now(dt.timezone.utc)+dt.timedelta(hours=2)}
@asynccontextmanager
async def life(app):
    import time
    w._start_time=time.time()-9400
    if port!=8003: w._broker,w._history=B(),h
    else: w._history=TradeHistory(MemoryStore())
    yield
w.app.router.lifespan_context=life
import uvicorn; uvicorn.run(w.app,port=port,log_level='warning')
