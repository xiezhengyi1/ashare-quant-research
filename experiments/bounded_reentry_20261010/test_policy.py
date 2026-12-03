from quantlab.core.bounded_reentry import BoundedReentry

def stopped():
    p=BoundedReentry()
    assert p.step(0,100000,True,False)==(0,False)
    assert p.step(1,89000,False,True)==(2,False)
    return p

def test_sell_block_prevents_cooldown():
    p=stopped()
    for i in range(2,40):assert p.step(i,89000,False,True)==(2,False)
    assert p.flat_since is None

def test_cooldown_and_gate_and_peak_retention():
    p=stopped()
    for i in range(2,22):assert p.step(i,89000,True,True)==(2,False)
    assert p.step(22,89000,True,False)==(2,False)
    assert p.step(23,89000,True,True)==(1,True)
    assert p.high_watermark==100000 and p.episode_peak==89000
    assert p.step(24,89000,False,True)==(1,False)

def test_episode_stop_and_second_cooldown():
    p=stopped();p.step(2,89000,True,True);p.step(22,89000,True,True)
    p.step(23,95000,False,True)
    assert p.step(24,92000,False,True)==(2,False)
    p.step(25,92000,True,True)
    assert p.step(44,92000,True,True)==(2,False)
    assert p.step(45,92000,True,True)==(1,True)
    assert p.high_watermark==100000

def test_global_stop_overrides_recovery_forever():
    p=stopped();p.step(2,89000,True,True);p.step(22,89000,True,True)
    assert p.step(23,86000,False,True)==(2,False)
    for i in range(24,60):assert p.step(i,86000,True,True)==(2,False)
    assert p.permanent and len(p.events)==1

def test_new_highwater_survives_later_recovery():
    p=BoundedReentry();p.step(0,120000,False,False)
    assert p.step(1,107000,False,True)==(2,False)
    p.step(2,107000,True,True)
    assert p.step(22,107000,True,True)==(1,True)
    assert p.high_watermark==120000
