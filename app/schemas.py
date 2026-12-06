from pydantic import BaseModel


class TicketResponse(BaseModel):
    ticket_id: str
    customer_name: str
    product: str
    issue_text: str
    priority: str
    category: str
    status: str
    created_at: str


class HealthResponse(BaseModel):
    status: str
    service: str
    total_tickets_loaded: int