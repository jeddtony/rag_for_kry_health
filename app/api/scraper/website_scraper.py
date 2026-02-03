from bs4 import BeautifulSoup
import requests
from requests.exceptions import RequestException, HTTPError, Timeout as RequestsTimeout
import logging
from typing import Optional
import time
import random
import asyncio
import os
import re
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

# HTML parser constant
HTML_PARSER = "html.parser"

# Try to import optional dependencies
try:
    import cloudscraper
    CLOUDSCRAPER_AVAILABLE = True
except ImportError:
    CLOUDSCRAPER_AVAILABLE = False
    logger.warning("cloudscraper not available. Install it for better anti-bot protection handling.")

try:
    from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False
    logger.warning("playwright not available. Install it for JavaScript-rendered content support.")


class WebsiteScraper:
    """
    A website scraper that can fetch website contents and links.
    Uses a hybrid approach: lightweight cloudscraper first, then Playwright as fallback.
    Uses caching to avoid parsing the same URL twice.
    """

    # Standard headers to fetch a website
    HEADERS = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
    }

    def __init__(self):
        self._soup_cache: dict[str, BeautifulSoup] = {}
        self._playwright: Optional[object] = None
        self._browser: Optional[object] = None
        self._executor: Optional[ThreadPoolExecutor] = None

    def _is_blocked_or_empty(self, soup: BeautifulSoup) -> bool:
        """
        Check if the response appears to be blocked or empty.
        Returns True if the page seems to be a challenge page or has no real content.
        Note: Language redirect pages are NOT considered blocked - they're valid content.
        """
        if not soup.title:
            # Check if there's at least some body content even without a title
            if soup.body:
                body_text = soup.body.get_text(strip=True)
                if len(body_text) > 100:  # Has substantial content despite no title
                    return False
            return True

        title_text = soup.title.string.lower() if soup.title.string else ""
        blocked_keywords = [
            "cloudflare",
            "checking your browser",
            "access denied",
            "captcha",
            "just a moment",
            "ddos protection",
            "please wait",
        ]

        if any(keyword in title_text for keyword in blocked_keywords):
            return True

        # Check if body has meaningful content
        if soup.body:
            body_text = soup.body.get_text(strip=True)
            # Reduced threshold - some pages might have less content but still be valid
            # Language selection pages often have minimal text but are valid
            if len(body_text) < 30:  # Very short content might indicate blocking
                return True

        return False

    def _get_soup_with_cloudscraper(self, url: str) -> Optional[BeautifulSoup]:
        """
        Try to fetch using cloudscraper (lightweight, handles Cloudflare).
        Returns BeautifulSoup if successful, None otherwise.
        Note: This may not handle JavaScript-based redirects.
        """
        if not CLOUDSCRAPER_AVAILABLE:
            return None

        try:
            scraper = cloudscraper.create_scraper(
                browser={
                    "browser": "chrome",
                    "platform": "windows",
                    "desktop": True,
                }
            )
            # Increased timeout for slow sites
            response = scraper.get(url, timeout=30, allow_redirects=True)
            response.raise_for_status()

            soup = BeautifulSoup(response.content, HTML_PARSER)

            # Check if we got real content
            # Note: If this is a redirect page (like language selection), 
            # we'll let Playwright handle it for better JavaScript support
            if not self._is_blocked_or_empty(soup):
                # Additional check: if the final URL is different, might be a redirect page
                # Let Playwright handle it for better JavaScript redirect support
                final_url = response.url
                if final_url != url:
                    logger.debug(f"cloudscraper detected redirect: {url} -> {final_url}")
                    # Still return if content is good, but Playwright might handle it better
                    return soup
                return soup

            logger.debug(f"cloudscraper returned blocked/empty content for {url}")
            return None
        except RequestsTimeout:
            logger.debug(f"cloudscraper timed out for {url}")
            return None
        except Exception as e:
            logger.debug(f"cloudscraper failed for {url}: {str(e)}")
            return None

    def _initialize_playwright_browser(self) -> None:
        """Initialize Playwright browser with optimized settings for HTTP/2 compatibility."""
        if not self._playwright:
            self._playwright = sync_playwright().start()
            # Launch browser with arguments to handle HTTP/2 issues
            self._browser = self._playwright.chromium.launch(
                headless=True,
                args=[
                    "--disable-blink-features=AutomationControlled",
                    "--disable-dev-shm-usage",
                    "--no-sandbox",
                    "--disable-setuid-sandbox",
                    "--disable-web-security",
                    "--disable-features=IsolateOrigins,site-per-process",
                    "--disable-http2",  # Disable HTTP/2 to avoid protocol errors
                ],
            )

    def _navigate_with_playwright(self, page: object, url: str) -> None:
        """Navigate to URL using Playwright with fallback strategies."""
        try:
            # First try: use 'load' state which is more reliable for some sites
            page.goto(url, wait_until="load", timeout=30000)
        except Exception:
            # Fallback: try with 'domcontentloaded' if 'load' fails
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=30000)
            except Exception:
                # Last resort: try with 'commit' (fastest, least reliable)
                page.goto(url, wait_until="commit", timeout=30000)
                # Wait manually for content
                time.sleep(3)

    def _cleanup_page_and_wait(self, page: Optional[object], attempt: int) -> None:
        """Clean up page and wait with exponential backoff."""
        if page:
            try:
                page.close()
            except Exception:
                pass
        time.sleep(2 ** attempt)  # Exponential backoff

    def _handle_playwright_error(
        self, error: Exception, url: str, attempt: int, retry_count: int, page: Optional[object]
    ) -> bool:
        """
        Handle Playwright errors with retry logic.
        Returns True if retry should happen, False otherwise.
        """
        error_str = str(error)
        
        # Clean up page on error
        self._cleanup_page_and_wait(page, 0)  # Don't wait, just cleanup
        
        # Check if it's an HTTP/2 protocol error
        if "ERR_HTTP2_PROTOCOL_ERROR" in error_str or "HTTP2" in error_str.upper():
            if attempt < retry_count:
                logger.warning(f"HTTP/2 protocol error on attempt {attempt + 1} for {url}, retrying...")
                # Reset browser for retry
                try:
                    if self._browser:
                        self._browser.close()
                        self._browser = None
                except Exception:
                    pass
                time.sleep(2 ** attempt)  # Exponential backoff
                return True
            raise RequestException(
                f"Playwright HTTP/2 protocol error for URL: {url}. "
                "The site may have strict HTTP/2 requirements or anti-bot protection."
            ) from error
        
        return False

    def _wait_for_redirects(self, page: object, original_url: str) -> None:
        """Wait for redirects and ensure page is fully loaded."""
        time.sleep(2)  # Wait for JavaScript redirects
        
        current_url = page.url
        
        # If URL changed, wait for the new page to fully load
        if current_url != original_url:
            logger.debug(f"Redirect detected: {original_url} -> {current_url}")
            try:
                page.wait_for_load_state("networkidle", timeout=20000)
            except PlaywrightTimeoutError:
                try:
                    page.wait_for_load_state("load", timeout=15000)
                except PlaywrightTimeoutError:
                    time.sleep(3)
        
        # Additional wait for any late-loading content
        time.sleep(random.uniform(1, 2))

    def _get_soup_with_playwright_sync(self, url: str, retry_count: int = 2) -> BeautifulSoup:
        """
        Internal sync method for Playwright scraping.
        This should be called from _get_soup_with_playwright which handles async context.
        """
        last_error = None
        
        for attempt in range(retry_count + 1):
            page = None
            try:
                # Initialize Playwright if not already done
                self._initialize_playwright_browser()

                page = self._browser.new_page()

                # Set realistic viewport and user agent
                page.set_viewport_size({"width": 1920, "height": 1080})
                page.set_extra_http_headers(self.HEADERS)

                # Navigate with fallback strategies
                self._navigate_with_playwright(page, url)
                
                # Wait for redirects and ensure page is loaded
                self._wait_for_redirects(page, url)

                # Get the page content
                content = page.content()
                page.close()
                page = None

                soup = BeautifulSoup(content, HTML_PARSER)

                # Check if we got real content
                if self._is_blocked_or_empty(soup):
                    raise RequestException(
                        f"Playwright returned blocked/empty content for URL: {url}"
                    )

                return soup
                
            except PlaywrightTimeoutError as e:
                last_error = e
                if attempt < retry_count:
                    logger.warning(f"Playwright timeout on attempt {attempt + 1} for {url}, retrying...")
                    self._cleanup_page_and_wait(page, attempt)
                    continue
                raise RequestException(
                    f"Playwright timeout while fetching URL: {url} - {str(e)}"
                ) from e
            except Exception as e:
                if self._handle_playwright_error(e, url, attempt, retry_count, page):
                    last_error = e
                    continue
                # For other errors, raise immediately
                raise RequestException(
                    f"Playwright failed to fetch website: {str(e)} for URL: {url}"
                ) from e
        
        # If we get here, all retries failed
        if last_error:
            raise RequestException(
                f"Playwright failed after {retry_count + 1} attempts for URL: {url}. "
                f"Last error: {str(last_error)}"
            ) from last_error
        raise RequestException(f"Playwright failed to fetch website for URL: {url}")

    def _get_soup_with_playwright(self, url: str, retry_count: int = 2) -> BeautifulSoup:
        """
        Fetch using Playwright (handles JavaScript and complex anti-bot measures).
        Properly handles language-based redirects and JavaScript redirects.
        Includes retry logic for HTTP/2 protocol errors.
        Runs sync Playwright code in thread pool executor if in async context.
        Raises RequestException if the request fails.
        """
        if not PLAYWRIGHT_AVAILABLE:
            raise RequestException(
                f"Playwright not available. Cannot fetch JavaScript-rendered content for URL: {url}"
            )

        # Check if we're in an async context (asyncio event loop is running)
        try:
            asyncio.get_running_loop()
            # We're in an async context, need to run sync Playwright in executor
            if not self._executor:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="playwright")
            
            # Run the sync Playwright code in the executor
            future = self._executor.submit(self._get_soup_with_playwright_sync, url, retry_count)
            return future.result(timeout=120)  # 2 minute timeout for the entire operation
        except RuntimeError:
            # No event loop running, we can use sync API directly
            return self._get_soup_with_playwright_sync(url, retry_count)

    def _get_soup_with_basic_requests(self, url: str) -> BeautifulSoup:
        """
        Fallback method using basic requests (only used if Playwright is not available).
        Raises RequestException if the request fails.
        """
        try:
            response = requests.get(url, headers=self.HEADERS, timeout=30, allow_redirects=True)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, HTML_PARSER)
            if not self._is_blocked_or_empty(soup):
                return soup
            raise RequestException(f"Basic requests returned blocked/empty content for URL: {url}")
        except RequestsTimeout as e:
            raise RequestException(
                f"Request timed out for URL: {url}. "
                "The site may be slow or require JavaScript. Install Playwright for better support."
            ) from e
        except HTTPError as e:
            raise RequestException(
                f"Failed to fetch website: HTTP {e.response.status_code} - {e.response.reason} for URL: {url}"
            ) from e
        except RequestException as e:
            raise RequestException(f"Failed to fetch website: {str(e)} for URL: {url}") from e

    def _get_soup(self, url: str) -> BeautifulSoup:
        """
        Get BeautifulSoup object for a URL, using cache if available.
        Uses hybrid approach: tries cloudscraper first, falls back to Playwright.
        Raises RequestException if all methods fail.
        """
        if url not in self._soup_cache:
            # Try cloudscraper first (lightweight, fast)
            soup = self._get_soup_with_cloudscraper(url)
            if soup:
                self._soup_cache[url] = soup
                return soup

            # Fallback to Playwright (slower but more reliable)
            # This is especially important for sites with JavaScript redirects
            logger.info(f"Falling back to Playwright for {url}")
            try:
                soup = self._get_soup_with_playwright(url)
                self._soup_cache[url] = soup
                return soup
            except RequestException as e:
                # If Playwright is available but failed, don't try basic requests
                # Basic requests won't handle JavaScript redirects anyway
                if PLAYWRIGHT_AVAILABLE:
                    raise RequestException(
                        f"Playwright failed to fetch website: {str(e)} for URL: {url}. "
                        "The site may require JavaScript or have strong anti-bot protection."
                    ) from e
                
                # Only try basic requests if Playwright is not available
                soup = self._get_soup_with_basic_requests(url)
                self._soup_cache[url] = soup
                return soup

        return self._soup_cache[url]

    def __del__(self):
        """Clean up Playwright resources on deletion."""
        if self._browser:
            try:
                self._browser.close()
            except Exception:
                pass
        if self._playwright:
            try:
                self._playwright.stop()
            except Exception:
                pass
        if self._executor:
            try:
                self._executor.shutdown(wait=False)
            except Exception:
                pass

    def fetch_website_contents(self, url: str) -> str:
        """
        Return the title and contents of the website at the given url;
        truncate to 2,000 characters as a sensible limit.
        """
        soup = self._get_soup(url)
        title = soup.title.string if soup.title else "No title found"
        if soup.body:
            for irrelevant in soup.body(["script", "style", "img", "input"]):
                irrelevant.decompose()
            text = soup.body.get_text(separator="\n", strip=True)
        else:
            text = ""
        return (title + "\n\n" + text)[:2_000]

    def fetch_website_links(self, url: str) -> list[str]:
        """
        Return the links on the website at the given url.
        """
        soup = self._get_soup(url)
        links = [link.get("href") for link in soup.find_all("a")]
        return [link for link in links if link]

    def scrape_kry_articles(self, output_dir: str) -> None:
        """
        Scrape articles from https://www.kry.se/din-halsa/ and save strictly the article content as Markdown.
        """
        base_url = "https://www.kry.se/din-halsa/"
        
        # Ensure output directory exists
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        logger.info(f"Fetching main page: {base_url}")
        soup = self._get_soup(base_url)
        
        # Extract article links
        # Selector based on analysis: a[id^="article|"]
        article_links = []
        for a in soup.find_all("a", id=re.compile(r"^article\|")):
            href = a.get("href")
            if href:
                # Handle relative URLs if necessary (though usually they are absolute or relative to root)
                if href.startswith("/"):
                    href = "https://www.kry.se" + href
                article_links.append(href)
        
        # Remove duplicates
        article_links = list(set(article_links))
        logger.info(f"Found {len(article_links)} articles.")

        for i, link in enumerate(article_links):
            try:
                logger.info(f"Processing ({i+1}/{len(article_links)}): {link}")
                article_soup = self._get_soup(link)
                
                # Extract Title
                title_tag = article_soup.find("h1")
                title = title_tag.get_text(strip=True) if title_tag else "No Title"
                
                # Extract Date (optional, mostly for record)
                # Structure might vary, looking for a likely date container or just skip
                
                # Extract Content
                # We want p, h2, h3, ul, li from the main content area.
                # Since there isn't a specific id for content, we can try to locate the main container
                # or just grab all relevant tags from the body, filtering out nav/footer if possible.
                # A heuristic approach: find the h1's parent or the common container for text.
                # Based on analysis, standard semantic tags are used.
                
                markdown_content = f"# {title}\n\n"
                
                # Find the main content container. 
                # often it's a div with a specific class or check for the h1 parent.
                # If we just grab all ps and hs from body, we might get footer/header stuff.
                # Let's try to identify the main article container.
                # If specific container is hard to find blindly, we iterate over all siblings of h1 or 
                # elements after h1.
                
                content_elements = []
                
                # diverse implementations might require finding a common wrapper.
                # Let's try to find a div that contains the h1 and has many p tags.
                # specific to Kry investigation:
                # The h1 is usually inside a explicit container.
                
                # Fallback: traverse from h1 next siblings?
                # or just find all p, h2, h3 in the body and filter out obvious menu items?
                
                # Better approach for this specific site based on typical structure:
                # The content is usually in a <main> tag or similar.
                main_tag = article_soup.find("main")
                if not main_tag:
                    main_tag = article_soup.body

                if main_tag:
                    for element in main_tag.find_all(['p', 'h2', 'h3', 'ul']):
                         # naive filter: skip empty elements
                        text = element.get_text(strip=True)
                        if not text and element.name != 'ul':
                            continue
                            
                        if element.name == 'h2':
                            markdown_content += f"## {text}\n\n"
                        elif element.name == 'h3':
                            markdown_content += f"### {text}\n\n"
                        elif element.name == 'p':
                            markdown_content += f"{text}\n\n"
                        elif element.name == 'ul':
                            for li in element.find_all('li'):
                                li_text = li.get_text(strip=True)
                                if li_text:
                                    markdown_content += f"- {li_text}\n"
                            markdown_content += "\n"

                # Define filename
                safe_title = re.sub(r'[^\w\s-]', '', title).strip().lower()
                safe_title = re.sub(r'[-\s]+', '-', safe_title)
                filename = f"{safe_title}.md"
                file_path = os.path.join(output_dir, filename)
                
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(markdown_content)
                
                logger.info(f"Saved: {filename}")
                
                # Politeness delay
                time.sleep(random.uniform(1, 2))
                
            except Exception as e:
                logger.error(f"Failed to process {link}: {e}")


