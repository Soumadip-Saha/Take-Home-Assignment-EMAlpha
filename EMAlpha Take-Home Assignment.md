\# EMAlpha Take-Home Assignment

\#\# Local-Language Financial News Pipeline (V0)

\#\#\# Objective

Design and implement a \*\*V0 Local-Language Financial News Pipeline\*\* that runs daily for a configurable set of search queries.

The objective is to evaluate your ability to:

\- Design a scalable architecture  
\- Build a working end-to-end implementation  
\- Make sound engineering trade-offs  
\- Write clean, maintainable code  
\- Document your design decisions

\> \*\*Note:\*\* We are intentionally \*\*not\*\* providing an architecture. We want to understand how you approach system design from first principles.

\---

\# Problem Statement

Build a system that executes once every day for a configurable list of search queries.

For each query, the system should:

1\. Discover recent \*\*local-language news articles\*\*  
2\. Extract the article content  
3\. Determine whether the article is relevant to the query  
4\. Generate a relevance score  
5\. Determine the article sentiment with respect to the query  
6\. Store the processed articles  
7\. Expose the processed results through an API or structured output

\---

\# Example Configuration

\`\`\`json  
{  
  "queries": \[  
    {  
      "query": "Bank of Japan monetary policy",  
      "country": "JP",  
      "language": "ja"  
    },  
    {  
      "query": "Hungarian Central Bank",  
      "country": "HU",  
      "language": "hu"  
    }  
  \]  
}  
\`\`\`

\---

\# Functional Requirements

Your implementation should:

\#\#\# Scheduling

\- Run once every day  
\- Support configurable queries  
\- Queries may be stored in a configuration file or database

\---

\#\#\# News Discovery

For every query:

\- Discover recent articles  
\- Prioritize local-language news  
\- Fetch article content  
\- Handle unavailable pages gracefully

\---

\#\#\# Article Processing

Extract at minimum:

\- Title  
\- URL  
\- Publisher  
\- Publication Time  
\- Language  
\- Article Text (preferred) or meaningful excerpt

\---

\#\#\# Deduplication

Remove:

\- Exact duplicates  
\- Obvious duplicate stories from multiple sources

Document your approach.

\---

\#\#\# Relevance

Assign every article a relevance score between:

\`\`\`  
0.0 → Not Relevant  
1.0 → Highly Relevant  
\`\`\`

Explain how the score is generated.

\---

\#\#\# Sentiment

Assign:

\- Positive  
\- Neutral  
\- Negative

along with a sentiment score between:

\`\`\`  
\-1.0 → Very Negative  
\+1.0 → Very Positive  
\`\`\`

The sentiment should be \*\*with respect to the search query\*\*, not simply the writing style of the article.

\---

\#\#\# Storage

Persist the processed results.

SQLite or PostgreSQL are acceptable.

\---

\#\#\# Output

Expose the processed data using either:

\- REST API  
\- Structured JSON output

\---

\#\#\# Reliability

Handle failures gracefully, including:

\- Network failures  
\- Timeouts  
\- Invalid pages  
\- Parsing failures  
\- Missing fields

The system should continue processing remaining articles even if individual sources fail.

\---

\# Example Output

\`\`\`json  
{  
  "query": "Bank of Japan monetary policy",  
  "article": {  
    "title": "日本銀行、金融政策を維持",  
    "publisher": "Nikkei",  
    "url": "https://example.com/article",  
    "published\_at": "2026-07-15T09:10:00Z",  
    "language": "ja"  
  },  
  "relevance": {  
    "score": 0.93  
  },  
  "sentiment": {  
    "label": "Neutral",  
    "score": 0.07  
  }  
}  
\`\`\`

\---

\# Architecture Deliverable

Please include a document explaining:

\- Overall architecture  
\- Component responsibilities  
\- Data flow  
\- Scheduling approach  
\- Storage design  
\- Relevance pipeline  
\- Sentiment pipeline  
\- Error handling  
\- Logging strategy  
\- Assumptions made  
\- Production improvements

\---

\# Constraints

\- Support at least \*\*two non-English languages\*\*  
\- Process approximately \*\*10–20 recent articles per query\*\*  
\- Docker is preferred but optional  
\- Public/free APIs and libraries may be used  
\- Frontend is \*\*not required\*\*

\---

\# Deliverables

Please submit:

\- GitHub repository  
\- README  
\- Architecture diagram  
\- Setup instructions  
\- Sample configuration  
\- Sample output  
\- Assumptions  
\- Known limitations  
\- Unit tests for core functionality

\---

\# Evaluation Criteria

| Area | Weight |  
|------|---------:|  
| Architecture & Design | 25% |  
| Code Quality | 20% |  
| Relevance & Sentiment Approach | 20% |  
| Reliability & Error Handling | 15% |  
| Local Language Support | 10% |  
| Documentation | 10% |

\---

\# Time Expectation

Please spend \*\*no more than 6–8 hours\*\* on this assignment.

We are \*\*not\*\* expecting a production-ready system.

We are primarily evaluating:

\- Architecture  
\- Engineering decisions  
\- Code quality  
\- Communication  
\- Ability to deliver a functional V0

\---

\# Bonus (Optional)

If time permits, discuss or implement any of the following:

\- Parallel processing  
\- Configurable scoring thresholds  
\- Retry/backoff strategy  
\- Metrics and monitoring  
\- Incremental crawling  
\- Caching  
\- Queue-based architecture  
\- Containerization  
\- CI/CD pipeline  
\- Production scaling considerations  
