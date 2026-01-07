import os
import re
import logging
import asyncio
from typing import List, Optional, Any
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from pathlib import Path

import discord
import aiohttp
import google.generativeai as genai
from PIL import Image
from bs4 import BeautifulSoup
from dotenv import load_dotenv


#あーーーーーーーーーーーー
#obsidian本当にいいから使った方がいい
#notionも捨てたわけじゃないけど僕の場合チーム作業より個人の思想を語ることが多いから
#第２の脳っていうのはガチだと思う



logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("ObsidianBot")

@dataclass(frozen=True)
class BotConfig:
    discord_token: str
    gemini_api_key: str
    target_channel_id: int
    vault_path: Path
    owner_id: int # 追加
    trigger_emoji: str = "📝"
    max_history: int = 100
    model_name: str = "gemini-1.5-flash"

    @classmethod
    def from_env(cls) -> "BotConfig":
        load_dotenv()
        try:
            return cls(
                discord_token=os.environ["DISCORD_TOKEN"],
                gemini_api_key=os.environ["GEMINI_API_KEY"],
                target_channel_id=int(os.environ["TARGET_CHANNEL_ID"]),
                vault_path=Path(os.environ["VAULT_PATH"]).resolve(),
                owner_id=int(os.environ["OWNER_ID"])
            )
        except (KeyError, ValueError) as e:
            logger.critical(f"Configuration Error: {e}")
            raise

@dataclass
class ParsedNote:
    filename: str
    content: str

class WebFetcher:
    
    EXCLUDED_EXTS = {'.png', '.jpg', '.jpeg', '.gif', '.webp'}
    EXCLUDED_DOMAINS = {"tenor.com"}

    def __init__(self, session: aiohttp.ClientSession):
        self.session = session
        self.headers = {'User-Agent': 'Mozilla/5.0 (compatible; ObsidianBot/1.0)'}

    async def fetch_text(self, url: str) -> Optional[str]:
        if any(url.lower().endswith(ext) for ext in self.EXCLUDED_EXTS):
            return None
        if any(d in url.lower() for d in self.EXCLUDED_DOMAINS):
            return None

        try:
            async with self.session.get(url, headers=self.headers, timeout=5) as resp:
                if resp.status != 200:
                    return None
                html = await resp.text()
                
            return await asyncio.to_thread(self._parse_html, html, url)
        except Exception as e:
            logger.warning(f"Failed to fetch {url}: {e}")
            return None

    def _parse_html(self, html: str, url: str) -> str:
        soup = BeautifulSoup(html, 'html.parser')
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        
        title = soup.title.string if soup.title else "No Title"
        text = soup.get_text(separator=' ', strip=True)[:1000]
        return f"\n[Reference: {title}]\nURL: {url}\nExcerpt: {text}...\n"

    async def fetch_image(self, url: str) -> Optional[Image.Image]:
        try:
            async with self.session.get(url) as resp:
                if resp.status == 200:
                    data = await resp.read()
                    # CPUバウンドな画像処理は別スレッドで
                    return await asyncio.to_thread(lambda: Image.open(BytesIO(data)))
        except Exception as e:
            logger.error(f"Image download error: {e}")
        return None

class ObsidianVault:  
    def __init__(self, vault_path: Path):
        self.vault_path = vault_path
        if not self.vault_path.exists():
            logger.warning(f"Vault path does not exist: {self.vault_path}")

    async def get_existing_notes(self) -> List[str]:
        return await asyncio.to_thread(self._get_notes_sync)

    def _get_notes_sync(self) -> List[str]:
        notes = []
        for root, _, files in os.walk(self.vault_path):
            for file in files:
                if file.endswith(".md"):
                    notes.append(os.path.splitext(file)[0])
        return sorted(notes, key=len, reverse=True)

    async def save_note(self, note: ParsedNote) -> Optional[str]:
        return await asyncio.to_thread(self._save_note_sync, note)

    def _save_note_sync(self, note: ParsedNote) -> Optional[str]:
        clean_name = re.sub(r'[\\/:*?"<>|]', '_', note.filename.strip())
        if not clean_name:
            clean_name = "Untitled_Note"

        file_path = self.vault_path / f"{clean_name}.md"
        mode = "a" if file_path.exists() else "w"
        prefix = "\n\n---\n\n" if mode == "a" else ""

        try:
            with open(file_path, mode, encoding='utf-8') as f:
                f.write(f"{prefix}{note.content}")
            logger.info(f"Saved note: {clean_name}")
            return clean_name
        except IOError as e:
            logger.error(f"Failed to write file {clean_name}: {e}")
            return None

class AIProcessor:
    PROMPT_TEMPLATE = """
ROLE: Text Clustering & Tagging Engine for Obsidian.
INPUT: Multimodal chat logs (Text, Images, Web Context).
OUTPUT: Structured data separated by delimiters.

# DATE_CONTEXT
Today is: {today_str}

# HANDLING_MEDIA_AND_LINKS
- **Images**: Analyze image content for context.
- **Web Context**: Use provided web content to classify the topic accurately.

# LINKING_RULES (Atomic & Concept Density)
- PRESERVE existing `[[ ]]`.
- LINK: High-density nouns, Actions, Emotions, Subjects.
- IGNORE: Generic nouns, Evaluations, Degree adverbs.

# CLUSTERING_LOGIC (High Granularity for Tech)
1. **Technical/Specialized Topics**: **MUST BE SPLIT** into separate notes.
   - Do NOT bundle distinct technical concepts (e.g., "Future of LLM" and "HTSR Theory") into a single "AI" note.
   - Even if the text is short, if it mentions a specific paper, theory, or distinct technology (e.g., `[[HTSR Theory]]`, `[[Branchless]]`), create a separate file for it.
2. **General Discussions**: Broader topics can be grouped together.
3. **Misc/Daily Tweets**: Trivial thoughts go to `[[{today_str}]]`.

# OUTPUT_FORMAT_STRICT
- No blockquotes (`>`) or code blocks.
- Insert line breaks naturally.
- Separator: `<<<SPLIT>>>`
- Format:
    FILENAME: [[Specific_Topic_Title]]
    CONTENT: Combined_text...
"""

    _SPLIT_PATTERN = re.compile(r'<<<SPLIT>>>')
    _PARSE_PATTERN = re.compile(r'FILENAME:\s*\[\[(.*?)\]\]\s*CONTENT:\s*(.*)', re.DOTALL | re.IGNORECASE)
    _FILENAME_CLEAN_PATTERN = re.compile(r'[^a-zA-Z0-9\s]')
    _QUOTE_REMOVE_PATTERN = re.compile(r'^>\s?', re.MULTILINE)

    def __init__(self, api_key: str, model_name: str):
        genai.configure(api_key=api_key)
        self.model_name = model_name
        self.system_instruction = self._build_system_prompt()
        self.model = genai.GenerativeModel(
            model_name=self.model_name,
            system_instruction=self.system_instruction
        )

    def _build_system_prompt(self) -> str:
        today_str = datetime.now().strftime("%Y_%m_%d")
        return self.PROMPT_TEMPLATE.format(today_str=today_str)

    async def generate_notes(self, inputs: List[Any]) -> List[ParsedNote]:
        try:
            response = await self.model.generate_content_async(inputs)
            return self._parse_response(response.text)
        except Exception as e:
            logger.error(f"Gemini API Error: {e}")
            raise

    def _parse_response(self, text: str) -> List[ParsedNote]:
        # マークダウンつぶす
        text = text.replace("```markdown", "").replace("```", "")
        text = self._QUOTE_REMOVE_PATTERN.sub('', text)
        
        sections = self._SPLIT_PATTERN.split(text)
        results = []

        for section in sections:
            if not section.strip():
                continue
            
            match = self._PARSE_PATTERN.search(section)
            if match:
                fname, content = match.groups()
                clean_fname = self._clean_filename_inner(fname.strip())
                results.append(ParsedNote(filename=clean_fname, content=content.strip()))
        
        return results

    def _clean_filename_inner(self, filename: str) -> str:
        if not self._FILENAME_CLEAN_PATTERN.search(filename):
             return filename.replace(' ', '')
        return filename

class ObsidianBot(discord.Client):
    def __init__(self, config: BotConfig):
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(intents=intents)
        
        self.config = config
        self.vault = ObsidianVault(config.vault_path)
        # AIは初期化するけどWebFetcherはsetup_hookでSession確立後に作成
        self.ai = AIProcessor(config.gemini_api_key, config.model_name)
        self.http_session: Optional[aiohttp.ClientSession] = None
        self.web: Optional[WebFetcher] = None
        
        # URL抽出用Regex
        self.url_pattern = re.compile(
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        )

    async def setup_hook(self):
        self.http_session = aiohttp.ClientSession()
        self.web = WebFetcher(self.http_session)

    async def close(self):
        if self.http_session:
            await self.http_session.close()
        await super().close()

    async def on_ready(self):
        logger.info(f'Logged in as {self.user} (ID: {self.user.id})')

    async def on_raw_reaction_add(self, payload: discord.RawReactionActionEvent):
        if (payload.user_id == self.user.id or 
            payload.channel_id != self.config.target_channel_id or 
            str(payload.emoji) != self.config.trigger_emoji):
            return

        channel = self.get_channel(payload.channel_id)
        if not channel: return

        try:
            target_msg = await channel.fetch_message(payload.message_id)
            await self._process_conversation(target_msg, payload.user_id)
        except Exception as e:
            logger.exception("Error processing reaction")
            await channel.send(f"これは僕悪くない: {str(e)}")

    async def _process_conversation(self, end_msg: discord.Message, target_user_id: int):
        logger.info(f"Starting process for user {target_user_id}")
        await end_msg.add_reaction("🔄")



        messages = await self._collect_history(end_msg, target_user_id)
        if not messages:
            await end_msg.remove_reaction("🔄", self.user)
            return

        try:
            ai_inputs = await self._build_ai_inputs(messages)
            
            parsed_notes = await self.ai.generate_notes(ai_inputs)
            
            if target_user_id == self.config.owner_id:
                saved_links = await self._save_results(parsed_notes)

                if saved_links:
                    await end_msg.reply(f"Saved: {', '.join(saved_links)}")
                    await end_msg.add_reaction("✅")
                else:
                    await end_msg.reply("No content extracted.")
            else:
                if not parsed_notes:
                    await end_msg.reply("No content extracted.")
                else:
                    for note in parsed_notes:
                        header = f"**{note.filename}**\n\n"
                        full_text = header + note.content
                        
                        # Discordの2000文字制限対策
                        if len(full_text) > 2000:
                            file_data = BytesIO(note.content.encode('utf-8'))
                            await end_msg.reply(
                                content=f"**{note.filename}** (Long content)",
                                file=discord.File(file_data, filename=f"{note.filename}.md")
                            )
                        else:
                            await end_msg.reply(full_text)
                    await end_msg.add_reaction("✅")

        except Exception as e:
            logger.error(f"failed: {e}", exc_info=True)
            await end_msg.reply(f"なんでエラーなんキレそう: {e}")
        finally:
            await end_msg.remove_reaction("🔄", self.user)

    async def _collect_history(self, end_msg: discord.Message, target_user_id: int) -> List[discord.Message]:
        collected = [end_msg]
        async for msg in end_msg.channel.history(limit=self.config.max_history, before=end_msg):
            if msg.author.bot:
                if "Saved" in msg.content:
                    break
                continue
            if msg.author.id == target_user_id:
                collected.append(msg)
        return collected

    async def _build_ai_inputs(self, messages: List[discord.Message]) -> List[Any]:
        ai_inputs = []
        # 非同期でノート一覧を取得
        existing_notes = await self.vault.get_existing_notes()
    
        for msg in reversed(messages):
            # 画像
            for attachment in msg.attachments:
                if attachment.content_type and attachment.content_type.startswith('image'):
                    img = await self.web.fetch_image(attachment.url)
                    if img:
                        ai_inputs.append(img)
            
            # テキスト処理
            text_content = msg.content
            urls = self.url_pattern.findall(text_content)            
            # あえての逐次処理でAIにしっかり伝えたい
            for url in urls:
                web_ctx = await self.web.fetch_text(url)
                if web_ctx:
                    ai_inputs.append(web_ctx)

            for note in existing_notes:
                pattern = rf'(?<!\[\[){re.escape(note)}(?!\]\])'
                text_content = re.sub(pattern, f"[[{note}]]", text_content, flags=re.IGNORECASE)
            
            if text_content.strip():
                ai_inputs.append(text_content)
        
        return ai_inputs

    async def _save_results(self, parsed_notes: List[ParsedNote]) -> List[str]:
        saved_links = []
        for note in parsed_notes:
            saved_name = await self.vault.save_note(note)
            if saved_name:
                saved_links.append(f"[[{saved_name}]]")
        return saved_links

if __name__ == "__main__":
    try:
        config = BotConfig.from_env()
        bot = ObsidianBot(config)
        bot.run(config.discord_token)
    except Exception as e:
        logger.critical(f"Fatal Startup Error: {e}")