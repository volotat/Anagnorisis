# Samsung Smart TV Client (`clients/tizen/`)

Compatible with Samsung Smart TVs running **Tizen OS 5.5+**.

This wrapper packages the shared 10-foot UI from `clients/tv-web/` together with
Samsung remote hardware key bindings (`tizen-bridge.js`) and optional hardware
4K playback (`webapis.avplay`) into a sideloadable `.wgt` app.

## 1. Enable Developer Mode on Your Samsung TV
1. Open the **Apps** screen on your TV.
2. Press the **123** (number pad) button on your remote and enter **`12345`**.
3. Toggle **Developer Mode** to **ON**.
4. Enter the **local LAN IP address of the computer** you will sideload from (not the TV's IP).
5. Fully restart the TV (hold the remote Power button for ~5 seconds until the Samsung logo appears, or unplug briefly).

## 2. Build & Sideload the `.wgt` Package

### Option A: `apps2samsung-cli`
If `apps2samsung-cli` is on your `PATH` (or pointed to via `APPS2SAMSUNG_CLI`):
```bash
./clients/tizen/build.sh --deploy <YOUR_TV_LAN_IP>
```
Pass `--server http://<your-server>` if you want your personal server URL pre-filled in your local `.wgt` build without committing it to git.

### Option B: Tizen Studio CLI (`build.sh`)
1. Install **Tizen Studio** (with **TV Extensions** and **Samsung Certificate Extension** via Package Manager).
2. Open **Certificate Manager**, sign in to your Samsung account, and create a Samsung TV certificate profile linked to your TV's DUID (for example named `SamsungTV`).
3. Run:
   ```bash
   ./clients/tizen/build.sh --profile SamsungTV --deploy <YOUR_TV_LAN_IP>
   ```

### Option C: Tizen Studio IDE
1. Stage `clients/tizen/dist/` and import it via **File → Import → Tizen → Tizen Project**.
2. Connect to your TV in **Device Manager** (`<YOUR_TV_LAN_IP>`), right-click → **Permit to install applications**.
3. Right-click the project → **Run As → Tizen Web Application**.

## 3. First Launch on the TV
1. Launch **Anagnorisis** from your TV's Apps screen.
2. On the setup screen, enter your Anagnorisis server URL (e.g. `http://anagnorisis.local:5001` or `http://192.168.1.100:5001`) and press **OK** on **Connect**.
3. Choose **Pair with 6-Digit Code** — the TV displays a 6-character code (e.g. `K4M-9XP`).
4. On your phone or laptop on the same LAN, open **`http://<your-server>/account`**, enter that code under **Pair a TV or Device**, and click **Approve Device**.
5. The TV signs in automatically with a revocable 90-day Bearer token (you can revoke it anytime from `/account`).

## Notes & Tips
- **Browser Preview:** Before sideloading changes to the TV, test the exact same UI instantly in any desktop browser at `http://<your-server>/tv/` using arrow keys, Enter, and Backspace/Esc.
- **Certificate Renewal:** Samsung developer certificates expire after roughly 1 year. An already-installed app keeps running, and you only need to renew your certificate when pushing a new `.wgt` update.
- **DNS Resolution on TV:** If you use a custom local hostname, make sure your TV's DNS points to your router/local DNS server; otherwise enter your server's static LAN IP (`http://192.168.x.x:5001`).
