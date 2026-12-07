from fastapi import APIRouter

from app.api import (
    ai_runs,
    auth,
    batches,
    health,
    model_releases,
    machine,
    notifications,
    pill_events,
    stats,
    targets,
    thingsboard,
    training_jobs,
    tray_results,
    users,
)

api_router = APIRouter(prefix='/api')
api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(users.router)
api_router.include_router(targets.router)
api_router.include_router(batches.router)
api_router.include_router(pill_events.router)
api_router.include_router(tray_results.router)
api_router.include_router(stats.router)
api_router.include_router(ai_runs.router)
api_router.include_router(thingsboard.router)
api_router.include_router(model_releases.router)
api_router.include_router(model_releases.device_router)
api_router.include_router(training_jobs.router)
api_router.include_router(machine.router)
api_router.include_router(notifications.router)

__all__ = ['api_router']
