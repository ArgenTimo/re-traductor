from __future__ import annotations

from callsubs.bus import AsrFinal, Control, EventBus, HealthStatus, SubtitleClear


async def test_fanout_and_type_filter() -> None:
    bus = EventBus()
    all_ = bus.subscribe()
    ctl = bus.subscribe([Control])
    bus.publish(SubtitleClear("incoming"))
    bus.publish(Control("toggle", "outgoing"))
    assert isinstance(await all_.get(), SubtitleClear)
    assert isinstance(await all_.get(), Control)
    assert await ctl.get() == Control("toggle", "outgoing")
    assert ctl.queue.empty()


async def test_slow_subscriber_drops_oldest() -> None:
    bus = EventBus()
    sub = bus.subscribe(maxsize=2)
    for i in range(5):
        bus.publish(AsrFinal("incoming", i, "x", 0.0))
    assert sub.dropped == 3
    got = [await sub.get(), await sub.get()]
    assert [e.utt_id for e in got if isinstance(e, AsrFinal)] == [3, 4]


async def test_unsubscribe() -> None:
    bus = EventBus()
    sub = bus.subscribe()
    sub.close()
    bus.publish(HealthStatus("ok"))
    assert sub.queue.empty()
