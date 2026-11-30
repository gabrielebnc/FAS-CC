from fastapi import APIRouter, HTTPException, Query
from ..connectors import KafkaConsumerMonitor, KafkaConsumerTrips

router = APIRouter(
    prefix="/monitor",
    tags=["monitor"],
    responses={404: {"description": "Not found"}},
)

@router.get("/")
def monitor_endpoint():
    return KafkaConsumerMonitor.data_store["latest_message"]


@router.get("/trips")
async def trip_window(run_id: str, start_count: int = Query(ge=0), end_count: int = Query(ge=0)):
    try:
        values = KafkaConsumerTrips.store.window(run_id, start_count, end_count)
    except LookupError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=410, detail=str(error)) from error
    return dict(run_id=run_id, start_count=start_count, end_count=end_count, overheads=values)
