"""Autonomy layer: missions, behaviors and pluggable decision/perception modules.

Extension points
----------------
* :class:`pi_auv.autonomy.interfaces.AutonomyPolicy` - decides the next
  :class:`~pi_auv.types.Setpoint` from navigation + perception.
* :class:`pi_auv.autonomy.interfaces.PerceptionModule` - turns raw sensors into
  :class:`~pi_auv.autonomy.interfaces.Perception` (detections, hazards).

Register implementations with :mod:`pi_auv.autonomy.plugins` so they can be
selected by name from configuration or the CLI.
"""

from pi_auv.autonomy.executive import MissionExecutive
from pi_auv.autonomy.interfaces import AutonomyContext, AutonomyPolicy, Detection, Perception, PerceptionModule
from pi_auv.autonomy.mission import Mission, Task, TaskKind

__all__ = [
    "AutonomyContext",
    "AutonomyPolicy",
    "Detection",
    "Mission",
    "MissionExecutive",
    "Perception",
    "PerceptionModule",
    "Task",
    "TaskKind",
]
