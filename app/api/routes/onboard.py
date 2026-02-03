from fastapi import APIRouter, HTTPException, Response
from app.llm.base import LLMBase
from typing import Any
from app.api.scraper.website_scraper import WebsiteScraper
from app.models import CompanyRequest
from requests.exceptions import RequestException
import json

router = APIRouter(prefix="/onboard", tags=["onboard"])

@router.options("/company/")
async def options_company() -> Response:
    """Handle CORS preflight requests."""
    return Response(status_code=200)

@router.post("/company/")
def get_company(company_request: CompanyRequest) -> Any:
    """
    Get a company's information from its website.

    Args:
        company_request: A CompanyRequest object containing the URL of the company's website

    Returns:
        A dictionary containing the company's information
    """ 

    scraper = WebsiteScraper()
    try:
        website_contents = scraper.fetch_website_contents(company_request.url)
    except RequestException as e:
        raise HTTPException(status_code=400, detail=str(e))
    
    llm = LLMBase()
    response = llm.generate(website_contents)
    return json.loads(response)

@router.get("/website/")
def get_website() -> Any:
    url = "https://www.flutterwave.com"
    scraper = WebsiteScraper()
    website_contents = scraper.fetch_website_contents(url)
    return {"contents": website_contents}