"""Exercise a running Explorer or its portable export in Chromium.

Point the CLI at two offline demo runs, two non-model CPU histories, a failed
run and their profile sessions. No execution, retry or fixture injection here.
Playwright lives in the operator's browser environment, not the app wheel.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def populated_pixels(canvas):
    return canvas.evaluate("""el => {
        const pixels = el.getContext("2d").getImageData(0,0,el.width,el.height).data;
        let n = 0;
        for(let i=3; i<pixels.length; i+=4) if(pixels[i]) n++;
        return n;
    }""")


def exercise(page, address, args):
    page.set_default_timeout(10000)
    page.goto(address)
    item = page.locator
    item("#modelInfo").filter(has_text="mmCIF").wait_for()
    runs = item("#runs .run")
    before = runs.count()
    report = {"runs": before, "model": item("#modelInfo").inner_text()}
    if args.screenshot:
        page.screenshot(path=str(args.screenshot))

    with page.expect_download() as download:
        item("#csv").click()
    with download.value.path().open(newline="") as stream:
        source = next(csv.DictReader(stream))
    metric = item("#metric").input_value()
    value = float(item("#currentValue").get_attribute("title"))
    require(value == float(source[metric]), "The displayed point is not the downloaded assessment")
    with page.expect_download() as download:
        item("#coords").click()
    report["coordinate_bytes"] = download.value.path().stat().st_size
    require(report["coordinate_bytes"] > 0, "Empty coordinate download")

    canvas = item("#space")
    bounds = canvas.bounding_box()
    x, y = (bounds["x"] + bounds["width"] / 2, bounds["y"] + bounds["height"] / 2)
    pixels = [populated_pixels(canvas)]
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 54, y - 39, steps=9)
    page.mouse.up()
    page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    pixels.append(populated_pixels(canvas))
    require(min(pixels) > 0 and pixels[0] != pixels[1], "Drag did not rotate the rendered geometry")
    item("#reset").click()
    report["visible_pixels"] = pixels
    alternate = runs.filter(has_text="坐标分析完成").nth(1).get_attribute("data-id")
    item("#compare").select_option(alternate)
    item("#overlay:enabled").wait_for(state="visible")
    item("#overlay").select_option(index=1)
    item("#modelInfo").filter(has_text=" + ").wait_for()
    report["overlay"] = item("#modelInfo").inner_text()
    if args.interrupt:
        previous = item("#legend").inner_text()
        unavailable = runs.filter(has_text="已完成").first.get_attribute("data-id")
        page.route("**/api/run/" + unavailable, lambda route: route.abort(), times=1)
        item("#compare").select_option(unavailable)
        item("#notice").wait_for()
        require(item("#compare").input_value() == alternate and item("#legend").inner_text() == previous,
                "An interrupted comparison relabelled the old layers")
        require(" + " in item("#modelInfo").inner_text(), "Interrupted overlay lost its original context")
        item("#reload").click()
        item("#notice").wait_for(state="hidden")
        report["comparison_rollback"] = item("#compare").input_value() == alternate

    item("#search").fill("profiling_cpu")
    item("#status").select_option("completed")
    require(runs.count() == 2, "Expected two distinct completed CPU trajectories")
    item("#order").select_option("count")
    runs.nth(0).click()
    item("#history tr").nth(2).wait_for()
    secondary = runs.nth(1).get_attribute("data-id")
    item("#compare").select_option(secondary)
    item("#plot path").nth(1).wait_for(state="attached")
    item("#metric").select_option("weighted_score")
    item("#order").select_option("desc")
    item("#plot circle[role=button]").first.click()
    require("Step 0" in item("#rowLabel").inner_text(), "Point did not update the history panel")
    item("#history tr").nth(1).click()
    require("Step 1" in item("#rowLabel").inner_text(), "Row did not select the original assessment")
    require(item("#values").is_hidden() and item("#sequence").is_hidden(), "Unrequested details expanded")
    item("#chains summary").click()
    item("#scores summary").click()
    require(item("#sequence p").first.is_visible() and item("#values dd").first.is_visible(), "No linked detail")
    require(item("#coords").is_hidden(), "A previous trajectory's coordinates leaked into this one")
    report["selected"] = item("#rowLabel").inner_text()
    item("#status").select_option("failed")
    item("#runWarning").filter(has_text="unknown").wait_for()
    require(item("#history tr").count() == 0 and item("#csv").is_hidden(), "Fabricated failed history")
    item("#search").fill("")
    item("#status").select_option("")
    item("#perfTab").click()
    item("#sessions .panel").first.wait_for()
    item("#sessions details summary").filter(has_text="主机时间线").first.click()
    report["timeline_rows"] = item("#sessions details svg").count()
    require(report["timeline_rows"] and "OutcomeUnknown" in item("#sessions").inner_text(),
            "Missing host spans or failure status")
    report["device_panels"] = item("#monitor .facts").count()
    if args.host_samples:
        require(report["device_panels"] > 0, "No observed devices")
    item("#dataTab").click()
    page.set_viewport_size({"width": 390, "height": 820})
    require(page.evaluate("document.documentElement.scrollWidth <= innerWidth"), "Mobile viewport overflow")
    if args.wait_new:
        print("Ready for a new directory", flush=True)
        runs.nth(before).wait_for(state="attached", timeout=60000)
        report["refreshed_runs"] = runs.count()
    require(item("#notice").is_hidden(), item("#notice").text_content())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("view", help="Local exported HTML path or private loopback URL")
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--host-samples", action="store_true")
    parser.add_argument("--interrupt", action="store_true",
                        help="Interrupt one real comparison request and check the displayed layers")
    parser.add_argument("--wait-new", action="store_true",
                        help="Allow one minute to publish a further real run into a selected root")
    args = parser.parse_args()
    offline = Path(args.view).is_file()
    if offline and (args.wait_new or args.interrupt):
        parser.error("Refresh and interruption checks require a live view")
    address = Path(args.view).resolve().as_uri() if offline else args.view
    origin = urlparse(address)
    if not offline and (origin.scheme != "http" or origin.hostname != "127.0.0.1"):
        parser.error("Expected a file or the CLI's loopback URL")
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1360, "height": 878}, offline=offline)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda req: errors.append("Off-origin network request")
                if urlparse(req.url).scheme in ("http", "https") and urlparse(req.url).netloc != origin.netloc
                else None)
        report = exercise(page, address, args)
        report["chromium"] = browser.version
        browser.close()
    require(not errors, "; ".join(errors))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
