"""
LinkedIn multi-image post via Playwright persistent browser session.
Uploads 4 images + caption, pauses before clicking Post for user review.
"""
import asyncio
from playwright.async_api import async_playwright

PROFILE_DIR = "C:/Users/bryso/.claude/playwright-profiles/linkedin"
LINKEDIN_POST_URL = "https://www.linkedin.com/feed/"

VISUALS_DIR = "C:/Users/bryso/sp500-rl-portfolio-agent-dashboard-v1/runs/alpha_v8_learner/linkedin_visuals"
MEDIA_PATHS = [
    f"{VISUALS_DIR}/v4_00_hook_text.png",
    f"{VISUALS_DIR}/v4_01_equity_curve.jpg",
    f"{VISUALS_DIR}/v4_02_strategy_bars.jpg",
    f"{VISUALS_DIR}/v4_03_training_journey.jpg",
]

CAPTION = """I built an RL agent to trade 50 S&P 500 stocks. PPO, Set Transformer, GNN \u2014 the whole stack. Monthly rebalancing, 10bps transaction costs, no lookahead bias.

On validation data (2021-2023), it learned. Val IR hit 0.70 at update 2,000 out of 6,000. That's real signal \u2014 not random.

Then I ran it on 2024 test data.

13% CAGR. The S&P 500 did 29%. A dead-simple momentum strategy did 43%.

Honestly, the agent got crushed.

Here's what went wrong: it couldn't see market cap. It treated NVDA the same as a $5B mid-cap. In a year where mega-caps ripped, that's fatal. No fundamentals, no macro context, no regime awareness. Just price history through a keyhole.

The training curve tells the story better than I can. Peaked at update 2,000, then collapsed. Early stopping saved the best checkpoint, but the model had already started overfitting to validation dynamics that didn't carry forward.

Three things I'd do differently:
\u2022 Add market cap and fundamental features (the agent was literally blind to size)
\u2022 Walk-forward validation instead of fixed train/val/test splits
\u2022 Cap-weighted benchmark \u2014 equal-weight vs cap-weight is an unfair comparison in a mega-cap rally

The momentum baseline beating a neural network with 6,000 training updates is humbling. But that's the point. You don't learn this from a textbook.

Building v9 now.

#ReinforcementLearning #QuantFinance #MachineLearning #PPO #SP500 #AlgoTrading #BuildInPublic"""


async def post_to_linkedin():
    async with async_playwright() as p:
        context = await p.chromium.launch_persistent_context(
            user_data_dir=PROFILE_DIR,
            headless=False,
            viewport={"width": 1280, "height": 900},
            args=["--disable-blink-features=AutomationControlled"],
        )
        page = context.pages[0] if context.pages else await context.new_page()

        await page.goto(LINKEDIN_POST_URL, wait_until="domcontentloaded")
        await page.wait_for_timeout(4000)

        # Click "Start a post"
        print("[1/4] Opening post composer...")
        try:
            start_post = page.locator("button.share-box-feed-entry__trigger")
            await start_post.wait_for(state="visible", timeout=10000)
            await start_post.click()
        except Exception:
            try:
                start_post = page.locator("button:has-text('Start a post')").first
                await start_post.wait_for(state="visible", timeout=5000)
                await start_post.click()
            except Exception:
                print("NOT_LOGGED_IN: Please log in manually, then rerun.")
                await page.wait_for_timeout(120000)
                await context.close()
                return

        await page.wait_for_timeout(2000)

        # Upload all images at once via single file chooser (multi-select)
        print(f"[2/4] Uploading {len(MEDIA_PATHS)} images...")
        for f in MEDIA_PATHS:
            print(f"  -> {f.split('/')[-1]}")

        async with page.expect_file_chooser(timeout=15000) as fc_info:
            clicked = False
            for selector in [
                "button[aria-label='Add media']",
                "button[aria-label='Add a photo']",
            ]:
                try:
                    btn = page.locator(selector).first
                    if await btn.is_visible(timeout=3000):
                        await btn.click()
                        clicked = True
                        break
                except Exception:
                    continue
            if not clicked:
                print("WARNING: Could not find media button")

        file_chooser = await fc_info.value
        await file_chooser.set_files(MEDIA_PATHS)
        print("  All files injected (no OS dialog).")
        await page.wait_for_timeout(5000)

        # Click through media editor (Next / Done)
        for _attempt in range(8):
            editor_clicked = False
            for selector in [
                "button:has-text('Next')",
                "button:has-text('Done')",
                "button[aria-label='Done']",
                "button[aria-label='Save']",
            ]:
                try:
                    btn = page.locator(selector).first
                    if await btn.is_visible(timeout=2000):
                        await btn.click()
                        print(f"  Media editor: clicked '{selector}'")
                        editor_clicked = True
                        await page.wait_for_timeout(2500)
                        break
                except Exception:
                    continue
            if not editor_clicked:
                break

        await page.wait_for_timeout(2000)

        # Type the caption
        print("[3/4] Typing caption...")
        try:
            editor = page.locator("div.ql-editor[data-placeholder]")
            await editor.wait_for(state="visible", timeout=5000)
        except Exception:
            editor = page.locator("div[role='textbox'][contenteditable]").first
            await editor.wait_for(state="visible", timeout=5000)

        await editor.click()
        await editor.fill(CAPTION)
        await page.wait_for_timeout(1500)

        # PAUSE — do NOT click Post automatically
        print("\n" + "=" * 60)
        print("[4/4] POST READY — NOT SUBMITTED")
        print("=" * 60)
        print("Review the post in the browser window.")
        print("If it looks good, click 'Post' manually.")
        print("Or close the browser to cancel.")
        print("=" * 60)

        # Keep browser open for manual review
        await page.wait_for_timeout(300000)  # 5 minutes
        await context.close()


asyncio.run(post_to_linkedin())
