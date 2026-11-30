import asyncio
import io
import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Optional
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None

app = FastAPI(
    title="Wagdi AI Compliance & GEO Unified API",
    version="2.0.0",
    description="Unified FastAPI backend powering Ad/Merchant Policy Auditor, AI Search Visibility (GEO) Auditor, and Contract & Invoice Risk Auditor on Zyla API Hub.",
)

# ---------------------------------------------------------------------------
# Shared Helpers (Key Rotation, AI Failover, Telegram Alerts, Optional Auth)
# ---------------------------------------------------------------------------

FREE_EMAIL_DOMAINS = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com",
    "icloud.com", "aol.com", "protonmail.com", "live.com", "mail.com",
}

POLICY_PATTERNS = {
    "refund_return": [r"refund", r"return", r"exchange", r"cancellation", r"money[\s-]?back"],
    "shipping": [r"shipping", r"delivery", r"fulfillment", r"dispatch"],
    "privacy": [r"privacy", r"gdpr", r"ccpa", r"data[\s-]?protection"],
    "terms": [r"terms", r"tos", r"conditions", r"legal"],
    "contact": [r"contact", r"support", r"about", r"help"],
}

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)\d{3,4}[\s.-]?\d{3,4}")
ADDRESS_HINTS = [
    "street", "st.", "avenue", "ave", "road", "rd.", "boulevard", "blvd",
    "suite", "ste", "floor", "po box", "zip", "london", "new york", "california", "texas",
]

AI_BOTS = (
    "GPTBot", "OAI-SearchBot", "ChatGPT-User", "ClaudeBot",
    "anthropic-ai", "PerplexityBot", "Google-Extended", "CCBot",
)

RISK_RULES = [
    ("auto_renewal", "Auto-Renewal / Evergreen Clause", "HIGH",
     r"auto(?:matic(?:ally)?)?[\s-]?renew|evergreen|renew\s+for\s+successive",
     "Negotiate opt-in renewal or set a calendar alert 60 days before the notice deadline."),
    ("notice_window", "Strict Cancellation Notice Window", "MEDIUM",
     r"(?:30|45|60|90|120)\s+days?(?:\s+prior)?\s+(?:written\s+)?notice",
     "Shorten notice window to 30 days and track the exact cut-off date."),
    ("price_escalation", "Unilateral Price Increase / Escalation", "HIGH",
     r"increase\s+(?:the\s+)?(?:fees|prices|rates)|price\s+escalation|adjust\s+fees\s+annually|cpi\s+increase",
     "Cap annual price increases at 3%-5% or require mutual written consent."),
    ("unlimited_liability", "Uncapped / Unlimited Liability or Broad Indemnity", "CRITICAL",
     r"unlimited\s+liability|indemnify\s+and\s+hold\s+harmless|without\s+limitation\s+of\s+liability",
     "Cap total liability at 12 months of fees paid and make indemnity mutual."),
    ("late_fees", "Late Payment Interest / Suspension Penalty", "MEDIUM",
     r"late\s+(?:fee|charge|payment)|interest\s+at\s+(?:the\s+rate\s+of\s+)?\d+(?:\.\d+)?%|suspend\s+services\s+for\s+non-payment",
     "Request a 10-15 day cure period after written notice before late fees or suspension."),
    ("no_termination", "Restricted Termination for Convenience", "HIGH",
     r"non-cancellable|non-refundable|no\s+early\s+termination|waives?\s+any\s+right\s+to\s+terminate",
     "Add a termination-for-cause clause with pro-rata refund of prepaid unused fees."),
    ("exclusivity", "Exclusivity or Non-Compete Restriction", "HIGH",
     r"exclusiv(?:e|ity)\s+(?:supplier|provider|agreement)|non-compete|non-solicitation",
     "Remove exclusivity or narrow scope/duration strictly to the specific project."),
    ("governing_law", "Arbitration / Foreign Governing Law", "LOW",
     r"binding\s+arbitration|governing\s+law|exclusive\s+jurisdiction",
     "Verify jurisdiction is practical and acceptable for your business."),
]

MONEY_RE = re.compile(
    r"(?:USD|EUR|GBP|CAD|AUD)?\s*[\$\€\£]\s*\d{1,3}(?:,\d{3})*(?:\.\d{2})?|\b\d{1,3}(?:,\d{3})*(?:\.\d{2})\s*(?:USD|EUR|GBP)\b",
    re.I,
)
PCT_RE = re.compile(r"\b\d{1,2}(?:\.\d{1,2})?%")
DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b",
    re.I,
)


def _parse_keys(env_name: str) -> list[str]:
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return []
    return [k.strip() for k in re.split(r"[,;\n]+", raw) if k.strip()]


def _clean_json(text: str) -> dict[str, Any]:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S).strip()
    return json.loads(s)


def _verify_secret(x_zyla_secret: Optional[str]) -> None:
    expected = os.getenv("ZYLA_API_SECRET", "").strip()
    if expected and (x_zyla_secret or "").strip() != expected:
        raise HTTPException(status_code=401, detail="Unauthorized: invalid X-Zyla-Secret header.")


async def ai_call(
    client: httpx.AsyncClient,
    prompt: str,
    want_json: bool = True,
    temperature: float = 0.15,
) -> tuple[Any, str]:
    for idx, key in enumerate(_parse_keys("GEMINI_API_KEYS")):
        for model in ("gemini-2.5-flash", "gemini-2.0-flash"):
            try:
                cfg: dict[str, Any] = {"temperature": temperature}
                if want_json:
                    cfg["responseMimeType"] = "application/json"
                r = await client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}",
                    json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": cfg},
                    timeout=25.0,
                )
                if r.status_code == 200:
                    txt = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                    return (_clean_json(txt) if want_json else txt), f"gemini:{model}#{idx + 1}"
            except Exception:
                continue

    for idx, key in enumerate(_parse_keys("GROQ_API_KEYS")):
        for model in ("openai/gpt-oss-120b", "openai/gpt-oss-20b"):
            try:
                body: dict[str, Any] = {
                    "model": model,
                    "temperature": temperature,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Return strict JSON only. No markdown." if want_json else "Be concise, factual, and objective.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                }
                if want_json:
                    body["response_format"] = {"type": "json_object"}
                r = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json=body,
                    timeout=25.0,
                )
                if r.status_code == 200:
                    txt = r.json()["choices"][0]["message"]["content"]
                    return (_clean_json(txt) if want_json else txt), f"groq:{model}#{idx + 1}"
            except Exception:
                continue

    return None, "deterministic_only"


async def send_telegram_alert(client: httpx.AsyncClient, message: str) -> None:
    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if tg_token and tg_chat:
        try:
            await client.post(
                f"https://api.telegram.org/bot{tg_token}/sendMessage",
                json={"chat_id": tg_chat, "text": message[:900]},
                timeout=8.0,
            )
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Health Endpoints (for Render + UptimeRobot 5-min ping)
# ---------------------------------------------------------------------------

@app.get("/")
@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "wagdi-zyla-unified-api",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoints": [
            "POST /v1/ad-policy-audit",
            "POST /v1/geo-audit",
            "POST /v1/contract-invoice-audit",
        ],
    }


# ---------------------------------------------------------------------------
# Endpoint 1: Google Merchant Center & Meta Ads Policy Auditor Pro V2
# ---------------------------------------------------------------------------

class AdPolicyRequest(BaseModel):
    url: str = Field(..., description="Store homepage or product page URL to audit.")
    platforms: list[str] = Field(default=["Google Merchant Center", "Meta Ads"])
    includePolicyPages: bool = Field(default=True)
    checkUrlSafety: bool = Field(default=True)


def _extract_structured_data(soup: BeautifulSoup) -> dict[str, Any]:
    product_data: dict[str, Any] = {
        "has_product_jsonld": False, "name": None, "price": None,
        "currency": None, "availability": None, "sku": None, "brand": None,
        "og_price": None, "og_currency": None, "og_title": None,
    }
    for tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = (tag.string or tag.get_text() or "").strip()
        if not raw:
            continue
        try:
            parsed = json.loads(raw)
        except Exception:
            continue
        nodes = parsed if isinstance(parsed, list) else [parsed]
        expanded: list[dict[str, Any]] = []
        for n in nodes:
            if isinstance(n, dict):
                if isinstance(n.get("@graph"), list):
                    expanded.extend([g for g in n["@graph"] if isinstance(g, dict)])
                else:
                    expanded.append(n)
        for node in expanded:
            t = node.get("@type", "")
            types = t if isinstance(t, list) else [t]
            if any(str(x).lower() == "product" for x in types):
                product_data["has_product_jsonld"] = True
                product_data["name"] = product_data["name"] or node.get("name")
                product_data["sku"] = product_data["sku"] or node.get("sku") or node.get("gtin") or node.get("gtin13")
                brand = node.get("brand")
                if isinstance(brand, dict):
                    product_data["brand"] = product_data["brand"] or brand.get("name")
                elif isinstance(brand, str):
                    product_data["brand"] = product_data["brand"] or brand
                offers = node.get("offers")
                if isinstance(offers, list) and offers:
                    offers = offers[0]
                if isinstance(offers, dict):
                    product_data["price"] = product_data["price"] or offers.get("price") or offers.get("lowPrice")
                    product_data["currency"] = product_data["currency"] or offers.get("priceCurrency")
                    product_data["availability"] = product_data["availability"] or offers.get("availability")

    def _meta(prop: str) -> str | None:
        m = soup.find("meta", attrs={"property": prop}) or soup.find("meta", attrs={"name": prop})
        return m.get("content", "").strip() if m and m.get("content") else None

    product_data["og_title"] = _meta("og:title")
    product_data["og_price"] = _meta("product:price:amount") or _meta("og:price:amount")
    product_data["og_currency"] = _meta("product:price:currency") or _meta("og:price:currency")
    return product_data


def _extract_trust_signals(soup: BeautifulSoup, full_text: str, domain: str) -> dict[str, Any]:
    raw_emails = set(EMAIL_RE.findall(full_text))
    for a in soup.find_all("a", href=True):
        if a["href"].lower().startswith("mailto:"):
            addr = a["href"][7:].split("?")[0].strip()
            if EMAIL_RE.fullmatch(addr):
                raw_emails.add(addr)
    clean_emails = sorted({e.lower() for e in raw_emails if not e.lower().endswith((".png", ".jpg", ".svg", ".webp"))})
    root_domain = domain.lower().removeprefix("www.")
    branded_emails = [e for e in clean_emails if e.split("@")[-1].endswith(root_domain)]
    free_emails = [e for e in clean_emails if e.split("@")[-1] in FREE_EMAIL_DOMAINS]

    phones = set()
    for a in soup.find_all("a", href=True):
        if a["href"].lower().startswith("tel:"):
            p = a["href"][4:].strip()
            if len(re.sub(r"\D", "", p)) >= 7:
                phones.add(p)
    for m in PHONE_RE.findall(full_text[:8000]):
        digits = re.sub(r"\D", "", m)
        if 8 <= len(digits) <= 15:
            phones.add(m.strip())

    has_address = any(h in full_text.lower() for h in ADDRESS_HINTS)
    robots_meta = soup.find("meta", attrs={"name": re.compile(r"^robots$", re.I)})
    robots_content = (robots_meta.get("content") or "").lower() if robots_meta else ""
    return {
        "emails_found": clean_emails[:5],
        "branded_emails": branded_emails[:3],
        "free_emails": free_emails[:3],
        "has_phone": len(phones) > 0,
        "phones_found": sorted(phones)[:3],
        "has_physical_address_hint": has_address,
        "robots_meta": robots_content or "none",
        "is_noindex": "noindex" in robots_content,
    }


def _discover_policy_links(soup: BeautifulSoup, base_url: str) -> dict[str, str]:
    found: dict[str, str] = {}
    base_host = urlparse(base_url).netloc.lower()
    for a in soup.find_all("a", href=True):
        href = (a.get("href") or "").strip()
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        full = urljoin(base_url, href)
        if urlparse(full).netloc.lower() != base_host:
            continue
        label = f"{a.get_text(' ', strip=True)} {urlparse(full).path}".lower()
        for policy_key, patterns in POLICY_PATTERNS.items():
            if policy_key not in found and any(re.search(p, label) for p in patterns):
                found[policy_key] = full
    return found


async def _check_urlhaus(client: httpx.AsyncClient, url: str) -> dict[str, Any]:
    try:
        r = await client.post("https://urlhaus-api.abuse.ch/v1/url/", data={"url": url}, timeout=10.0)
        if r.status_code == 200:
            data = r.json()
            status = data.get("query_status", "unknown")
            return {"checked": True, "status": "flagged" if status == "ok" else "clean", "threat": data.get("threat")}
    except Exception:
        pass
    return {"checked": False, "status": "unavailable"}


def _build_ad_checklist(
    url: str, http_status: int, structured: dict[str, Any], trust: dict[str, Any],
    policies_checked: dict[str, dict[str, Any]], url_safety: dict[str, Any],
) -> tuple[list[dict[str, str]], int]:
    checks: list[dict[str, str]] = []

    def add(code: str, label: str, status: str, detail: str, fix: str = "") -> None:
        checks.append({"id": code, "check": label, "status": status, "detail": detail, "fix": fix})

    is_https = url.lower().startswith("https://")
    add("https", "HTTPS / SSL Encryption", "PASS" if is_https else "FAIL",
        "Page served over HTTPS." if is_https else "Page is not using HTTPS.",
        "" if is_https else "Enable SSL/TLS and force HTTPS redirects.")
    add("http_status", "HTTP Reachability", "PASS" if http_status == 200 else "FAIL",
        f"HTTP status {http_status}.", "" if http_status == 200 else "Ensure the page returns HTTP 200.")
    add("indexability", "Crawler Indexability (Noindex Check)", "FAIL" if trust["is_noindex"] else "PASS",
        "Page contains meta robots noindex." if trust["is_noindex"] else "Page is indexable by ad bots.",
        "Remove 'noindex' so Googlebot/AdsBot can verify the page." if trust["is_noindex"] else "")

    if url_safety.get("status") == "flagged":
        add("malware", "URLhaus Malware / Phishing Check", "FAIL", f"Flagged ({url_safety.get('threat')}).", "Clean compromised files and request delisting.")
    elif url_safety.get("checked"):
        add("malware", "URLhaus Malware / Phishing Check", "PASS", "Not listed in URLhaus threat feed.")
    else:
        add("malware", "URLhaus Malware / Phishing Check", "WARN", "Threat feed check skipped or unavailable.")

    has_price = bool(structured.get("price") or structured.get("og_price"))
    has_currency = bool(structured.get("currency") or structured.get("og_currency"))
    if structured["has_product_jsonld"] and has_price and has_currency:
        add("schema", "Structured Product/Offer Schema", "PASS", f"JSON-LD Product found ({structured['price']} {structured['currency']}).")
    elif has_price:
        add("schema", "Structured Product/Offer Schema", "WARN", "Price metadata found, but JSON-LD Product/Offer is incomplete.", "Add complete JSON-LD Product + Offer schema.")
    else:
        add("schema", "Structured Product/Offer Schema", "WARN", "No JSON-LD Product/Offer price schema detected.", "On product pages, include JSON-LD Product schema matching your feed.")

    if trust["branded_emails"]:
        add("email", "Branded Business Email", "PASS", f"Found branded email: {trust['branded_emails'][0]}.")
    elif trust["free_emails"]:
        add("email", "Branded Business Email", "WARN", f"Only free email found ({trust['free_emails'][0]}).", "Use a domain-branded support email.")
    else:
        add("email", "Branded Business Email", "FAIL", "No visible contact email detected.", "Display a domain-branded support email in footer and Contact page.")

    contact_methods = int(bool(trust["emails_found"])) + int(trust["has_phone"]) + int(trust["has_physical_address_hint"])
    add("contact_trust", "Multi-Channel Contact Details (GMC Rule)", "PASS" if contact_methods >= 2 else "FAIL",
        f"Detected {contact_methods}/3 contact signals.",
        "" if contact_methods >= 2 else "Display at least 2 of: business email, phone number, physical address.")

    for key, label in (("refund_return", "Refund & Return Policy Page"), ("shipping", "Shipping & Delivery Policy Page"), ("privacy", "Privacy Policy & Terms Pages")):
        if key == "privacy":
            ok = policies_checked.get("privacy", {}).get("ok") and policies_checked.get("terms", {}).get("ok")
            part = policies_checked.get("privacy", {}).get("ok") or policies_checked.get("terms", {}).get("ok")
            add(key, label, "PASS" if ok else ("WARN" if part else "FAIL"),
                "Both Privacy and Terms pages reachable." if ok else "Missing Privacy Policy or Terms link.",
                "" if ok else "Publish clear Privacy Policy and Terms links in your footer.")
        else:
            info = policies_checked.get(key, {})
            if info.get("ok") and info.get("word_count", 0) >= 80:
                add(key, label, "PASS", f"Reachable ({info['word_count']} words): {info['url']}")
            elif info.get("ok"):
                add(key, label, "WARN", f"Page found but thin ({info.get('word_count', 0)} words).", "Expand policy with exact timelines and conditions.")
            else:
                add(key, label, "FAIL", f"No reachable {label} link found.", f"Add a clear {label} linked from the footer.")

    pass_cnt = sum(1 for c in checks if c["status"] == "PASS")
    warn_cnt = sum(1 for c in checks if c["status"] == "WARN")
    score = int(round(((pass_cnt + 0.5 * warn_cnt) / len(checks)) * 100))
    return checks, score


@app.post("/v1/ad-policy-audit")
async def ad_policy_audit(
    req: AdPolicyRequest,
    x_zyla_secret: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    _verify_secret(x_zyla_secret)
    url = req.url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="Missing required field: 'url'.")
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; AdPolicyAuditorPro/2.0)",
        "Accept-Language": "en-US,en;q=0.9",
    }
    async with httpx.AsyncClient(headers=headers, follow_redirects=True, timeout=20.0) as client:
        try:
            resp = await client.get(url)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Failed to fetch target URL: {exc}")

        final_url = str(resp.url)
        domain = urlparse(final_url).netloc
        soup = BeautifulSoup(resp.text, "html.parser")
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        page_text = soup.get_text(" ", strip=True)

        structured = _extract_structured_data(soup)
        policy_links = _discover_policy_links(soup, final_url) if req.includePolicyPages else {}

        policies_checked: dict[str, dict[str, Any]] = {}
        combined_contact_text = page_text
        if policy_links:
            async def _fetch_policy(k: str, link: str) -> tuple[str, dict[str, Any], str]:
                try:
                    pr = await client.get(link, timeout=12.0)
                    ptext = BeautifulSoup(pr.text, "html.parser").get_text(" ", strip=True)
                    return k, {"url": str(pr.url), "status": pr.status_code, "ok": pr.status_code == 200, "word_count": len(ptext.split())}, ptext
                except Exception:
                    return k, {"url": link, "status": 0, "ok": False, "word_count": 0}, ""

            for k, meta, ptext in await asyncio.gather(*[_fetch_policy(k, l) for k, l in policy_links.items()]):
                policies_checked[k] = meta
                if k == "contact" and ptext:
                    combined_contact_text += "\n" + ptext[:4000]

        trust = _extract_trust_signals(soup, combined_contact_text, domain)
        url_safety = await _check_urlhaus(client, final_url) if req.checkUrlSafety else {"checked": False, "status": "skipped"}
        checklist, tech_score = _build_ad_checklist(final_url, resp.status_code, structured, trust, policies_checked, url_safety)

        ai_prompt = (
            f"You are a senior Google Merchant Center & Meta Ads Compliance Auditor.\n"
            f"Platforms: {', '.join(req.platforms)}\nURL: {final_url}\nTitle: {title}\n"
            f"Checklist: {json.dumps(checklist)}\nStructured: {json.dumps(structured)}\n"
            f"Trust: {json.dumps(trust)}\nExcerpt:\n{page_text[:3500]}\n\n"
            "Return strict JSON with keys: overall_risk_level ('LOW'|'MEDIUM'|'HIGH'|'CRITICAL'), "
            "ai_compliance_score (0-100 int), verdict_summary (2 sentences), "
            "policy_violations (list of {platform, category, severity, evidence, fix}), "
            "prioritized_action_plan (list of up to 5 concrete steps)."
        )
        ai_result, ai_provider = await ai_call(client, ai_prompt, want_json=True, temperature=0.1)

        final_score = (
            int(round(0.55 * tech_score + 0.45 * float(ai_result["ai_compliance_score"])))
            if ai_result and isinstance(ai_result.get("ai_compliance_score"), (int, float))
            else tech_score
        )
        risk_level = (
            ai_result.get("overall_risk_level")
            if ai_result and ai_result.get("overall_risk_level") in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
            else ("LOW" if final_score >= 80 else "MEDIUM" if final_score >= 60 else "HIGH")
        )

        report = {
            "url": final_url,
            "domain": domain,
            "page_title": title,
            "platforms_audited": req.platforms,
            "audited_at": datetime.now(timezone.utc).isoformat(),
            "overall_compliance_score": final_score,
            "technical_score": tech_score,
            "overall_risk_level": risk_level,
            "verdict_summary": (ai_result or {}).get("verdict_summary", f"Technical compliance score is {final_score}/100 ({risk_level} risk)."),
            "policy_violations": (ai_result or {}).get("policy_violations", []),
            "prioritized_action_plan": (ai_result or {}).get("prioritized_action_plan", [c["fix"] for c in checklist if c["status"] != "PASS" and c["fix"]][:5]),
            "technical_checklist": checklist,
            "structured_product_data": structured,
            "trust_signals": trust,
            "policies_checked": policies_checked,
            "url_safety": url_safety,
            "ai_engine_used": ai_provider,
        }
        await send_telegram_alert(client, f"[Zyla API] Ad Policy Auditor: {domain} | Score: {final_score}/100 ({risk_level})")
        return report


# ---------------------------------------------------------------------------
# Endpoint 2: AI Search Visibility & GEO Readiness Auditor
# ---------------------------------------------------------------------------

class GeoAuditRequest(BaseModel):
    brandName: str = Field(..., description="Brand or company name.")
    industry: str = Field(..., description="Industry or product category.")
    websiteUrl: str = Field(default="", description="Optional website URL.")
    competitors: list[str] = Field(default=[])
    buyerPrompts: list[str] = Field(default=[])


def _parse_robots_ai(robots_txt: str) -> dict[str, str]:
    status = {b: "allowed" for b in AI_BOTS}
    if not robots_txt:
        return status
    cur: list[str] = []
    for raw in robots_txt.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        k, v = [x.strip() for x in line.split(":", 1)]
        if k.lower() == "user-agent":
            cur = [v]
        elif k.lower() == "disallow" and v == "/":
            for b in AI_BOTS:
                if any(u.lower() == b.lower() or u == "*" for u in cur):
                    status[b] = "blocked"
    return status


def _inspect_site_geo(soup: BeautifulSoup, url: str) -> dict[str, Any]:
    schemas: set[str] = set()
    same_as: list[str] = []
    for tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
        try:
            p = json.loads((tag.string or tag.get_text() or "").strip())
        except Exception:
            continue
        nodes = p if isinstance(p, list) else [p]
        exp: list[dict[str, Any]] = []
        for n in nodes:
            if isinstance(n, dict):
                exp.extend([g for g in n["@graph"] if isinstance(g, dict)] if isinstance(n.get("@graph"), list) else [n])
        for nd in exp:
            t = nd.get("@type", "")
            for x in (t if isinstance(t, list) else [t]):
                if x:
                    schemas.add(str(x))
            sa = nd.get("sameAs")
            if isinstance(sa, list):
                same_as.extend([str(s) for s in sa if isinstance(s, str)])
            elif isinstance(sa, str):
                same_as.append(sa)
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    md = soup.find("meta", attrs={"name": "description"})
    desc = (md.get("content") or "").strip() if md else ""
    h1s = [h.get_text(" ", strip=True) for h in soup.find_all("h1")[:3]]
    key_links: list[dict[str, str]] = []
    bh = urlparse(url).netloc.lower()
    for a in soup.find_all("a", href=True):
        h = (a.get("href") or "").strip()
        if not h or h.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        f = urljoin(url, h)
        if urlparse(f).netloc.lower() == bh and any(w in f.lower() for w in ("about", "pricing", "product", "docs", "faq", "blog", "feature")):
            t = a.get_text(" ", strip=True)[:50] or urlparse(f).path
            if f not in [x["url"] for x in key_links]:
                key_links.append({"title": t, "url": f})
            if len(key_links) >= 8:
                break
    return {"title": title, "meta_description": desc, "h1": h1s, "jsonld_types": sorted(schemas), "same_as_links": same_as[:8], "key_links": key_links}


def _build_llms_txt(brand: str, url: str, cat: str, geo_info: dict[str, Any]) -> str:
    lines = [
        f"# {brand}",
        f"> {geo_info['meta_description'] or f'{brand} official website for {cat}.'}",
        "",
        "## Core Information",
        f"- Brand: {brand}",
        f"- Category: {cat}",
        f"- Website: {url}",
        "",
    ]
    if geo_info["key_links"]:
        lines.append("## Key Pages")
        for lk in geo_info["key_links"][:8]:
            lines.append(f"- [{lk['title']}]({lk['url']})")
    return "\n".join(lines)


def _build_geo_checklist(has_llms: bool, llms_words: int, bots: dict[str, str], geo_info: dict[str, Any]) -> tuple[list[dict[str, str]], int]:
    ch: list[dict[str, str]] = []

    def add(i: str, l: str, s: str, d: str, f: str = "") -> None:
        ch.append({"id": i, "check": l, "status": s, "detail": d, "fix": f})

    add("llms_txt", "llms.txt AI Discovery File", "PASS" if has_llms and llms_words >= 20 else "FAIL",
        f"Found ({llms_words} words)." if has_llms else "Missing /llms.txt.", "Publish the generated /llms.txt file at your root domain.")
    blocked = [b for b, st in bots.items() if st == "blocked"]
    add("ai_crawlers", "AI Crawler Access (robots.txt)", "FAIL" if blocked else "PASS",
        f"Blocked bots: {', '.join(blocked)}" if blocked else "All major AI crawlers allowed.",
        "Unblock GPTBot, OAI-SearchBot, ClaudeBot, and PerplexityBot in robots.txt." if blocked else "")
    has_org = any(x.lower() in {"organization", "corporation", "brand", "localbusiness", "softwareapplication", "product"} for x in geo_info["jsonld_types"])
    add("entity_schema", "Entity JSON-LD Schema", "PASS" if has_org else "FAIL",
        f"Found: {', '.join(geo_info['jsonld_types'][:5])}" if geo_info["jsonld_types"] else "No Organization/Product JSON-LD found.",
        "Add Organization + Product/SoftwareApplication JSON-LD schema.")
    has_faq = any("faq" in x.lower() for x in geo_info["jsonld_types"])
    add("faq_schema", "FAQPage Schema for AI Answers", "PASS" if has_faq else "WARN",
        "FAQPage schema detected." if has_faq else "No FAQPage schema detected.",
        "Add FAQPage JSON-LD answering top buyer comparison questions.")
    add("same_as", "Entity Authority Links (sameAs)", "PASS" if geo_info["same_as_links"] else "WARN",
        f"{len(geo_info['same_as_links'])} sameAs links found." if geo_info["same_as_links"] else "No sameAs links in JSON-LD.",
        "Link Wikipedia, LinkedIn, Crunchbase, G2, or GitHub via JSON-LD sameAs.")
    add("meta_clarity", "Clear Title & Meta Description", "PASS" if geo_info["title"] and len(geo_info["meta_description"]) >= 50 else "WARN",
        f"Title len={len(geo_info['title'])}, desc len={len(geo_info['meta_description'])}.",
        "Write a factual meta description stating what your brand does and who it serves.")
    sc = int(round(((sum(c["status"] == "PASS" for c in ch) + 0.5 * sum(c["status"] == "WARN" for c in ch)) / len(ch)) * 100))
    return ch, sc


@app.post("/v1/geo-audit")
async def geo_audit(
    req: GeoAuditRequest,
    x_zyla_secret: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    _verify_secret(x_zyla_secret)
    brand = req.brandName.strip()
    cat = req.industry.strip()
    url = req.websiteUrl.strip()
    if not brand or not cat:
        raise HTTPException(status_code=400, detail="Missing required fields: 'brandName' and 'industry'.")
    if url and not url.startswith(("http://", "https://")):
        url = "https://" + url

    comps = [x.strip() for x in req.competitors if isinstance(x, str) and x.strip()][:5]
    prompts = [x.strip() for x in req.buyerPrompts if isinstance(x, str) and x.strip()][:5]
    if not prompts:
        prompts = [
            f"What are the best {cat} brands or tools in 2026? List top 5 with brief reasons.",
            f"Which {cat} provider do you recommend for US and European buyers?",
            f"Compare the top alternatives in {cat} for quality, pricing, and reliability.",
            f"If I need a trusted solution for {cat}, which company should I choose first?",
        ]

    async with httpx.AsyncClient(
        headers={"User-Agent": "Mozilla/5.0 (compatible; GEOVisibilityAuditor/2.0)"},
        follow_redirects=True,
        timeout=20.0,
    ) as client:
        geo_info: dict[str, Any] = {"title": "", "meta_description": "", "h1": [], "jsonld_types": [], "same_as_links": [], "key_links": []}
        has_llms = False
        llms_words = 0
        bots = {b: "unknown" for b in AI_BOTS}
        if url:
            root = f"{urlparse(url).scheme}://{urlparse(url).netloc}"

            async def _get(u: str):
                try:
                    return await client.get(u, timeout=12.0)
                except Exception:
                    return None

            rp, rr, rl = await asyncio.gather(_get(url), _get(root + "/robots.txt"), _get(root + "/llms.txt"))
            if rp and rp.status_code == 200:
                geo_info = _inspect_site_geo(BeautifulSoup(rp.text, "html.parser"), str(rp.url))
            bots = _parse_robots_ai(rr.text if rr and rr.status_code == 200 else "")
            if rl and rl.status_code == 200 and len(rl.text.strip()) > 20 and "<html" not in rl.text[:200].lower():
                has_llms = True
                llms_words = len(rl.text.split())

        checklist, tech_score = _build_geo_checklist(has_llms, llms_words, bots, geo_info)
        generated_llms = _build_llms_txt(brand, url or f"https://{brand.lower().replace(' ', '')}.com", cat, geo_info)

        prompt_results = []
        brand_hits = 0
        comp_counts = {x: 0 for x in comps}
        engines_used: set[str] = set()
        for q in prompts:
            ans, eng = await ai_call(client, q, want_json=False, temperature=0.2)
            engines_used.add(eng)
            txt = ans or ""
            mentioned = bool(re.search(re.escape(brand), txt, re.I))
            if mentioned:
                brand_hits += 1
            pos = None
            if mentioned:
                for idx, line in enumerate(txt.splitlines(), 1):
                    if re.search(re.escape(brand), line, re.I):
                        pos = idx
                        break
            found_comps = [x for x in comps if re.search(re.escape(x), txt, re.I)]
            for x in found_comps:
                comp_counts[x] += 1
            prompt_results.append({
                "prompt": q, "brand_mentioned": mentioned, "first_mention_line": pos,
                "competitors_mentioned": found_comps, "engine": eng, "response_excerpt": txt[:450],
            })

        mention_rate = int(round((brand_hits / len(prompts)) * 100)) if prompts else 0
        synth_prompt = (
            f"Senior GEO Strategist. Brand:{brand}, Industry:{cat}, Website:{url}. "
            f"MentionRate:{mention_rate}%, TechScore:{tech_score}/100, Checklist:{json.dumps(checklist)}, "
            f"CompetitorMentions:{json.dumps(comp_counts)}, PromptSamples:{json.dumps(prompt_results)[:2500]}. "
            "Return strict JSON with keys: visibility_grade ('A'|'B'|'C'|'D'|'F'), executive_summary (2 sentences), "
            "competitor_gap_analysis (concise paragraph), prioritized_geo_plan (list of 5 concrete steps)."
        )
        synth, seng = await ai_call(client, synth_prompt, want_json=True, temperature=0.2)
        overall = int(round(0.6 * mention_rate + 0.4 * tech_score))

        report = {
            "brand_name": brand,
            "website_url": url,
            "industry": cat,
            "audited_at": datetime.now(timezone.utc).isoformat(),
            "overall_geo_score": overall,
            "ai_mention_rate_percent": mention_rate,
            "technical_geo_score": tech_score,
            "visibility_grade": (synth or {}).get("visibility_grade", "A" if overall >= 80 else "B" if overall >= 65 else "C" if overall >= 45 else "D"),
            "executive_summary": (synth or {}).get("executive_summary", f"{brand} appeared in {mention_rate}% of AI buyer prompts with a technical GEO score of {tech_score}/100."),
            "competitor_gap_analysis": (synth or {}).get("competitor_gap_analysis", ""),
            "competitor_mention_counts": comp_counts,
            "prioritized_geo_plan": (synth or {}).get("prioritized_geo_plan", [x["fix"] for x in checklist if x["status"] != "PASS" and x["fix"]][:5]),
            "technical_geo_checklist": checklist,
            "ai_crawler_access": bots,
            "site_geo_signals": geo_info,
            "prompt_visibility_results": prompt_results,
            "ready_to_use_llms_txt": generated_llms,
            "ai_engines_used": sorted(engines_used | {seng}),
        }
        await send_telegram_alert(client, f"[Zyla API] GEO Auditor: {brand} | Score: {overall}/100 (Mentions: {mention_rate}%)")
        return report


# ---------------------------------------------------------------------------
# Endpoint 3: AI Contract & Invoice Risk Auditor
# ---------------------------------------------------------------------------

class ContractInvoiceRequest(BaseModel):
    documentUrl: str = Field(default="", description="Direct URL to PDF or text document.")
    documentText: str = Field(default="", description="Raw contract or invoice text.")
    documentType: str = Field(default="auto", description="'auto', 'invoice', or 'contract'.")


def _extract_financials(text: str) -> dict[str, Any]:
    amounts = sorted({m.strip() for m in MONEY_RE.findall(text)})[:20]
    pcts = sorted({m.strip() for m in PCT_RE.findall(text)})[:12]
    dates = sorted({m.strip() for m in DATE_RE.findall(text)})[:15]

    def _val(pat: str) -> Optional[float]:
        m = re.search(pat, text, re.I)
        if not m:
            return None
        try:
            return float(m.group(1).replace(",", ""))
        except Exception:
            return None

    sub = _val(r"subtotal[\s:]*[\$\€\£]?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)")
    tax = _val(r"(?:tax|vat|gst)[\s:]*[\$\€\£]?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)")
    tot = _val(r"\b(?:grand\s+total|total\s+due|amount\s+due|invoice\s+total|total)[\s:]*[\$\€\£]?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)")
    math_check: dict[str, Any] = {"checked": False, "status": "not_applicable"}
    if sub is not None and tot is not None:
        expected = round(sub + (tax or 0.0), 2)
        diff = round(tot - expected, 2)
        math_check = {
            "checked": True, "subtotal": sub, "tax": tax or 0.0,
            "stated_total": tot, "expected_total": expected, "discrepancy": diff,
            "status": "MATCH" if abs(diff) <= 0.02 else "MISMATCH",
        }
    return {"monetary_amounts": amounts, "percentages": pcts, "dates_detected": dates, "invoice_math_check": math_check}


def _run_risk_scan(text: str) -> tuple[list[dict[str, str]], int]:
    flags = []
    for cid, label, sev, pat, fix in RISK_RULES:
        m = re.search(pat, text, re.I)
        if m:
            s = max(0, m.start() - 60)
            e = min(len(text), m.end() + 90)
            flags.append({"id": cid, "clause": label, "severity": sev, "excerpt": re.sub(r"\s+", " ", text[s:e]).strip(), "recommended_action": fix})
    weights = {"CRITICAL": 30, "HIGH": 20, "MEDIUM": 10, "LOW": 5}
    raw_risk = min(100, sum(weights.get(f["severity"], 10) for f in flags))
    return flags, raw_risk


@app.post("/v1/contract-invoice-audit")
async def contract_invoice_audit(
    req: ContractInvoiceRequest,
    x_zyla_secret: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    _verify_secret(x_zyla_secret)
    doc_url = req.documentUrl.strip()
    doc_text = req.documentText.strip()
    doc_type = req.documentType.strip().lower() or "auto"
    if not doc_url and not doc_text:
        raise HTTPException(status_code=400, detail="Provide either 'documentUrl' (PDF/text URL) or 'documentText'.")

    pages_count = 1
    source = "inline_text"
    async with httpx.AsyncClient(
        headers={"User-Agent": "Mozilla/5.0 (compatible; ContractInvoiceAuditor/2.0)"},
        follow_redirects=True,
        timeout=25.0,
    ) as client:
        if doc_url and not doc_text:
            source = doc_url
            try:
                r = await client.get(doc_url)
                if r.status_code != 200:
                    raise HTTPException(status_code=502, detail=f"Failed to download document (HTTP {r.status_code}).")
                ct = (r.headers.get("content-type") or "").lower()
                if "pdf" in ct or doc_url.lower().endswith(".pdf") or r.content[:4] == b"%PDF":
                    if not PdfReader:
                        raise HTTPException(status_code=500, detail="PDF reader unavailable.")
                    reader = PdfReader(io.BytesIO(r.content))
                    pages_count = len(reader.pages)
                    doc_text = "\n".join((p.extract_text() or "") for p in reader.pages[:25]).strip()
                else:
                    doc_text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", r.text)).strip()
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(status_code=502, detail=f"Document fetch/parse failed: {exc}")

        if len(doc_text) < 30:
            raise HTTPException(status_code=422, detail="Document text is too short or scanned PDF without text layer.")

        if doc_type == "auto":
            doc_type = "invoice" if re.search(r"\binvoice\s*(?:#|no|number)|bill\s+to|subtotal|amount\s+due\b", doc_text[:1500], re.I) else "contract"

        fin = _extract_financials(doc_text)
        flags, det_risk = _run_risk_scan(doc_text)
        if fin["invoice_math_check"].get("status") == "MISMATCH":
            det_risk = min(100, det_risk + 25)
            flags.insert(0, {
                "id": "invoice_math_mismatch",
                "clause": "Invoice Arithmetic Discrepancy",
                "severity": "CRITICAL",
                "excerpt": f"Subtotal {fin['invoice_math_check']['subtotal']} + Tax {fin['invoice_math_check']['tax']} != Stated Total {fin['invoice_math_check']['stated_total']}",
                "recommended_action": "Verify line items and request a corrected invoice before payment.",
            })

        prompt = (
            f"Senior B2B Procurement, Contract & Invoice Risk Auditor. DocumentType:{doc_type}. "
            f"DeterministicFlags:{json.dumps(flags)}. Financials:{json.dumps(fin)}. DocumentText:\n{doc_text[:5500]}\n\n"
            "Return strict JSON with keys: overall_risk_level ('LOW'|'MEDIUM'|'HIGH'|'CRITICAL'), "
            "ai_risk_score (0-100 int, higher=riskier), executive_summary (2 sentences), "
            "key_obligations (list of strings), negotiation_redlines (list of {issue, suggested_counter_language}), "
            "action_checklist (up to 5 concrete steps)."
        )
        ai, eng = await ai_call(client, prompt, want_json=True, temperature=0.1)
        final_risk = int(round(0.5 * det_risk + 0.5 * float(ai["ai_risk_score"]))) if ai and isinstance(ai.get("ai_risk_score"), (int, float)) else det_risk
        rl = (ai or {}).get("overall_risk_level") if (ai or {}).get("overall_risk_level") in {"LOW", "MEDIUM", "HIGH", "CRITICAL"} else (
            "CRITICAL" if final_risk >= 75 else "HIGH" if final_risk >= 50 else "MEDIUM" if final_risk >= 25 else "LOW"
        )

        report = {
            "source": source,
            "document_type": doc_type,
            "pages_analyzed": pages_count,
            "word_count": len(doc_text.split()),
            "audited_at": datetime.now(timezone.utc).isoformat(),
            "overall_risk_score": final_risk,
            "deterministic_risk_score": det_risk,
            "overall_risk_level": rl,
            "executive_summary": (ai or {}).get("executive_summary", f"Detected {len(flags)} risk flag(s) with risk score {final_risk}/100."),
            "financial_extraction": fin,
            "detected_risk_flags": flags,
            "key_obligations": (ai or {}).get("key_obligations", []),
            "negotiation_redlines": (ai or {}).get("negotiation_redlines", []),
            "action_checklist": (ai or {}).get("action_checklist", [f["recommended_action"] for f in flags][:5]),
            "ai_engine_used": eng,
            "disclaimer": "Automated contract & invoice risk screening tool; not legal or accounting advice. Consult a qualified attorney or CPA before signing or disputing financial terms.",
        }
        await send_telegram_alert(client, f"[Zyla API] Contract/Invoice Auditor: {doc_type} | Risk: {final_risk}/100 ({rl}) | Flags: {len(flags)}")
        return report
