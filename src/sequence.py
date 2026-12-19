from project import *
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler

def train():
    out = ROOT/'results'
    out.mkdir(exist_ok=True)
    d = load_data(DEFAULT_DATA)
    z = pd.get_dummies(d[['pm2.5']+WEATHER], columns=['cbwd'],dtype=float)
    z['missing'] = z['pm2.5'].isna().astype(float)
    z['pm2.5'] = z['pm2.5'].ffill()
    for period, values in [(24,d.index.hour),(12,d.index.month)]:
        z[f'sin{period}']=np.sin(values*2*np.pi/period)
        z[f'cos{period}']=np.cos(values*2*np.pi/period)
    tr = z.loc[:'2012']
    z = z.fillna(tr.median())
    scale = StandardScaler().fit(z.loc[:'2012'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    X = torch.tensor(scale.transform(z),dtype=torch.float32,device=device).unfold(0,24,1).transpose(1,2).contiguous()
    mu,sd = scale.mean_[0],scale.scale_[0]
    for h in [1,3,6,12]:
        torch.manual_seed(42)
        y=d['pm2.5'].shift(-h)
        t=d.index+pd.Timedelta(hours=h)
        ok=(y.notna() & d['pm2.5'].notna()).values
        def ids(mask):
            return torch.tensor(np.flatnonzero((mask & ok)[23:]),device=device)
        a,b,c=ids(t.year<=2012),ids(t.year==2013),ids(t.year==2014)
        Y=torch.tensor((y.values[23:]-mu)/sd,device=device,dtype=torch.float32)
        net=nn.ModuleList([nn.LSTM(X.size(2),64,2,dropout=.2,batch_first=True),nn.Linear(64,1)]).to(device)
        def forward(i):
            return net[1](net[0](X[i])[0][:,-1]).flatten()
        opt=torch.optim.Adam(net.parameters(),lr=.001)
        best=float('inf')
        log=[]
        for epoch in range(1,51):
            net.train()
            losses=[]
            for i in a[torch.randperm(len(a),device=device)].split(128):
                loss=(forward(i)-Y[i]).abs().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.detach()*len(i))
            net.eval()
            with torch.no_grad():
                val=(torch.cat([forward(i) for i in b.split(512)]).clamp_min(-mu/sd)-Y[b]).abs().mean().item()*sd
            log.append([epoch,sum(losses).item()*sd/len(a),val])
            if val<best:
                best,chosen=val,epoch
                torch.save(net.state_dict(),out/f'lstm{h}.pt')
            elif epoch-chosen>=8:
                break
        pd.DataFrame(log,columns=['epoch','train','validation']).to_csv(out/f'loss{h}.csv',index=False)
        net.load_state_dict(torch.load(out/f'lstm{h}.pt',weights_only=True))
        with torch.no_grad():
            pred=(torch.cat([forward(i) for i in c.split(512)])*sd+mu).clamp_min(0).cpu().numpy()
        pd.DataFrame({'time':t[c.cpu().numpy()+23],'LSTM':pred}).to_csv(out/f'seq{h}.csv',index=False)
        print(h,chosen,best,flush=True)

if __name__=='__main__':
    train()
