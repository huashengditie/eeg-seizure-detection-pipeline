from szrel.monitor.base import Monitor, WarningTrace
from szrel.monitor.baselines import ChannelRMSMonitor, ScoreMomentMonitor
from szrel.monitor.mmd import MMDMonitor, mmd2_unbiased

MONITORS = {m.name: m for m in (MMDMonitor, ChannelRMSMonitor, ScoreMomentMonitor)}

__all__ = ["Monitor", "WarningTrace", "MMDMonitor", "ChannelRMSMonitor",
           "ScoreMomentMonitor", "mmd2_unbiased", "MONITORS"]
