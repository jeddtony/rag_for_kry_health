from app.llm.ollama_client import OllamaClient


class LLMBase:
    def __init__(self):
        self.ollama_client = OllamaClient()

    def generate(self, prompt: str) -> str:
        """
        Generate a response from the LLM given a prompt string.
        
        Args:
            prompt: A string containing the website contents to analyze

        Returns:
            The LLM response
        """
        system_prompt = (
            "You are an expert in analyzing businesses based on the contents of their website. "
            "You should analyze the website and extract the company name, industry, the region or country or countries in which the business exists, "
            "and provide a detailed analysis of the business. "
            "In addition, provide a list of the main business competitors in the same region or country that the business operates in. "
            "For each competitor, include their company name, website (if available, otherwise return 'N/A'), and a link to their logo image (if available, otherwise return 'N/A'). "
            "Always respond with valid JSON format only, no additional text or markdown."
        )
        user_prompt = (
            "You have been given the contents of a website as text. Analyze the website and return a JSON object with the following structure:\n\n"
            "{\n"
            '  "company_name": "The name of the company",\n'
            '  "industry": "The industry the business operates in",\n'
            '  "regions": "The region or country or countries where the business exists",\n'
            '  "analysis": "A detailed analysis of the business based on the website contents",\n'
            '  "competitors": [\n'
            '    {\n'
            '      "name": "Competitor company name",\n'
            '      "website": "Competitor website URL or N/A",\n'
            '      "logo_url": "A URL linking to the competitor\'s logo image, or N/A if unavailable"\n'
            '    },\n'
            "    // Add more competitors as applicable\n"
            "  ]\n"
            "}\n\n"
            "Website contents:\n"
            f"{prompt}"
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        response = self.ollama_client.generate_text(messages)
        return response.message.content
