import sys
import os

# Add the project root to the python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.api.scraper.website_scraper import WebsiteScraper
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)

def main():
    scraper = WebsiteScraper()
    output_dir = "kry_articles_markdown"
    
    print("Starting Kry.se scraper...")
    scraper.scrape_kry_articles(output_dir)
    print("Scraping complete.")

if __name__ == "__main__":
    main()
