"""Research-only recovery policy; whole-account drawdown history is never reset."""
from dataclasses import dataclass,field

@dataclass
class BoundedReentry:
    high_watermark: float=100000.
    state: int=0
    permanent: bool=False
    flat_since: int|None=None
    recovering: bool=False
    episode_peak: float=0.
    events: list=field(default_factory=list)

    def step(self,index,nav,flat,gate):
        self.high_watermark=max(self.high_watermark,nav)
        drawdown=1-nav/self.high_watermark
        if drawdown>=.13:self.permanent=True
        if self.permanent:
            self.state=2
            return self.state,False
        if self.state==2:
            if not flat:return self.state,False
            if self.flat_since is None:self.flat_since=index
            if index-self.flat_since>=20 and gate:
                self.events.append(dict(flat_index=self.flat_since,resume_index=index,nav=nav,whole_account_peak=self.high_watermark))
                self.state=1;self.recovering=True;self.episode_peak=nav;self.flat_since=None
                return self.state,True
            return self.state,False
        if self.recovering:
            self.episode_peak=max(self.episode_peak,nav)
            if 1-nav/self.episode_peak>=.03:
                self.state=2;self.recovering=False;self.flat_since=None
        elif drawdown>=.10:
            self.state=2;self.flat_since=None
        elif drawdown>=.08:self.state=1
        return self.state,False
