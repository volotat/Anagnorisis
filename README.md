<!--[![Join on Reddit](https://img.shields.io/reddit/subreddit-subscribers/Anagnorisis?style=social)](https://www.reddit.com/r/Anagnorisis)-->

# Anagnorisis
[![Anagnorisis Health](https://oss-health-monitor.vercel.app/api/badge/volotat/Anagnorisis?v=2)](https://github.com/volotat/OSS-Health-Monitor)

Anagnorisis - is a local recommendation system that runs on your machine, learns your taste from your own ratings, and belongs to you.
It allows you to fine-tune models on your data to predict your data preferences. You can feed it as much of your personal data as you like and not be afraid of it leaking as all of it is stored and processed locally on your own computer. Targeted for a PC or Home server with at least 8GB VRAM GPU on the board. 

## Motivation
Every recommendation system you typically use from the cloud services (i.e. Youtube, Spotify, Tiktok, Twitter (X), Facebook and so on) is owned by someone whose interests aren't yours. It optimizes for engagement and other private metrics, you can't inspect, can't correct, and can't take with you when the service inevitably dies or even use the same recommendation model for different independent applications. This project aims to solve all of that.

Anagnorisis has the other arrangement that turns the whole client-server architecture upside down. The servers are now pure data-sharing thin hosts and all the main processing, search and recommendations are happening on your machine. You rate local or remote files and other data you own on a scale of 0 to 10. This feedback then used to locally train a recommendation model that scores everything you haven't rated yet automatically. You correct what it got wrong, that correction goes to the next round of training data. You repeat these steps again and again, getting each time model that better and better aligns to your preferences.  

The big vision of this project is to provide a platform that creates a local, private model of your interests. That likes what you like and sees importance where you would see it. Then you can use this model to search and filter local and global information on your behalf in a way you would do it yourself but in a much faster and efficient way. Making this platform (in the future) a go to place to see news, recommendations and insights, and so on, tailored specifically for you. As the internet gets populated with bots and all kinds of slop, a platform like this might create a necessary filter to be able to navigate in this chaotic information space effectively.

To find more about the project and ideas behind it you can read these articles:  
[Anagnorisis. Part 1: A Vision for Better Information Management.](https://volotat.github.io/p/anagnorisis-part-1-a-vision-for-better-information-management/)  
[Anagnorisis. Part 2: The Music Recommendation Algorithm.](https://volotat.github.io/p/anagnorisis-part-2-the-music-recommendation-algorithm/)  
[Anagnorisis. Part 3: Why Should You Go Local?](https://volotat.github.io/p/anagnorisis-part-3-why-should-you-go-local/)  
[Anagnorisis. Part 4: File Sharing is All We Need.](https://volotat.github.io/p/anagnorisis-part-4-file-sharing-is-all-we-need/)

And watch these videos:  
[Anagnorisis: Search Your Data Effectively (v0.3.1)](https://www.youtube.com/watch?v=X1Go7yYgFlY) - How to effectively search your data across all modules.  
[Anagnorisis: Music Module Preview (v0.1.6)](https://www.youtube.com/watch?v=vux7mDaRCeY) - Presentation of 'Music' module usage. To see how the algorithm works in details, please read this wiki page: [Music](wiki/music.md)  
[Anagnorisis: Images module preview (v0.1.0)](https://www.youtube.com/watch?v=S70Lp0oL7aQ) - Presentation of 'Images' module usage. Or you can read the guide at the [Images wiki](wiki/images.md) page.  

## How search works

There are three search modes, that are used for different kind of search:

- **Filename-based search** is a typical fuzzy-matching search that compares your query with file names, both local and remote.
- **Content-based search** embeds the *file itself* with the embedding model and compares embedding of your query with the embeddings of files to find the best matches. Only local files are supported for that kind of search to avoid unsolicited downloads from the remote servers. 
- **Metadata-based search** embeds a *text description* of the file: its name and path, an automatic description from the descriptor model (only local), zero-shot tags (only local), internal metadata (EXIF, ID3 tags, etc.) (also only local), and the contents of its `{filename}.meta` sidecar (local and remote in case such file exists). This special file allows you to describe local files subjectively (i.e. "photo of MY grandpa") and have a completely personalized search because of it. For the remote files it acts as a lightweight proxy for an actual file content, allowing for semantic search and recommendation in distributed networks.

Two rules the project holds to:

- **Searching never uses the GPU.** Your query is embedded on the CPU, in-process. The GPU is used only by background tasks you can see and pause on the Task Manager page.
- **Remote files are never downloaded automatically.** Background indexing reads only local files. Only `.meta` files are read automatically from the remote servers as it is serves exactly as lightweight indexing proxy for actual files.

Because searching reads from the index rather than building it, files that have not been indexed yet simply do not appear in results. The status bar reports how many are still pending.

The `.meta` sidecars provides a distributed semantic index with no protocol. Just text files next to the main files is enough to search and recommend data from the remote servers with arbitrary data on them.

## How memory works

Every time you rate a file, the project writes a small Markdown file recording everything it knew about that file at that moment. They accumulate in `project_config/memory/<date>/<soft-hash>.md` and are the material the recommendation model is trained on.

A memory file holds the rating on its first line, then the file's name and path, the zero-shot tags and fingerprint from the embedding model, the descriptor model's description of the content, internal metadata (EXIF, ID3 and so on), and the contents of the file's `.meta` sidecar if it has one. In other words, a written account of the file with text as a proxy of its content.

**Why keep an proxy instead of pointing at the file:** Because the file path is not a reliable place to keep account of. It gets renamed, reorganised, moved to another drive, deleted; if it lives on someone else's server it can disappear without warning. A rating attached to a path would quietly rot. Your score stays valid whether or not the original file is still reachable.

The file is identified by a **soft hash**: a fingerprint computed from a few sampled blocks of its content plus its size, rather than the whole file. It is fast even on large files and cheap over a network, and because it describes content rather than location, moving or renaming a file does not lose a memory about rating the file. Memory files are grouped in dated folders, and when the same file has been rated more than once the most recent entry wins, so re-rating something supersedes your earlier opinion instead of contradicting it. In future It might also allow to track the change in the preferences over time and build even better time-dependent recommendations.

Rating a file is **an explicit action you took**, which is why this is the one case that allows to fetch a remote file, so the project automatically downloading it to describe it properly before saving into a memory. Background indexing never does this. The description and memory event creation happens as a background task and shown in the tasks manager UI.

**How the recommendation model uses it:** Training walks the memory folder and reads each file as a pair: the description, and the rating you gave it. The rating line is stripped before the description is embedded, so the model never sees the score it is being asked to predict, it has to learn from the content, not read the answer off the page.

What comes out is an evaluator model that could predict a rating for a file it has never seen before, stored as its `model_rating` in the DB for fast access. Sorting and recommendation then use your own rating where you have given one and fall back to the model's guess where you have not, so the ranking is your judgement wherever it exists and the model's imitation of it everywhere else. Some modules, such as the `Music` module additionally folds in play counts, skips and how long ago something was last played to build better recommendation list.

This is what creates the loop described at the top of this README: rate some files, train, let the model rate the rest, correct it where it is wrong. Each correction becomes another memory file, and the next round starts from a slightly better model.

## The standalone core engine

The part that describes, embeds and searches files lives in its own library, [`anagnorisis_core`](anagnorisis_core/README.md), with no web server, no database and no browser just an API served as a Python package with CLI on top. The application is a front end over it. Three things use this code: the web application, the `anagnorisis` CLI, and the data server. 

After installing the package the core functions of the app are available as a command line interface with `anag`, or `anagnorisis` pretext.
Say once where things are kept, and the rest needs no paths:

```bash
anag config set project_config_path ~/Desktop/Github/Anagnorisis/project_config
anag config set embedding_models_path ~/Desktop/Github/Anagnorisis/models

anag describe /mnt/media/images                  # write descriptions for files
anag index    /mnt/media/images                  # embed files and their descriptions them so they can be searched
anag search   "a quiet street at night" /mnt/media/images --mode semantic
anag rate     /mnt/media/images/dsc_0021.jpg 9   # save the given score to the memory
# or: anag rate --text "grainy night photos" 9
anag score    /mnt/media/images/scr_0091.jpg     # what the model predicts you would rate that  
# or: anag score --text "a quiet street at night" 
anag sort     /mnt/media/images --predicted
anag train
```

Pointing `project_config_path` at the application's own `project_config/` is what makes the two share one cache, one set of ratings and one trained model, the command line and the app then see the same library. That is also how the data server annotates a shared folder without running any of the web application. See [`data_server/README.md`](data_server/README.md) for the details.

The main goal of the core package is to have single independent reusable peace of code that could be used to create arbitrary applications on top of it that are still share the same memory and recommendation model.

## Benchmarks

The benchmarks exist for tracking purpose. Measurements are done with CLI, not a Flask app. The later will be somewhat slower because of additional complexity and logging overheads. Note that only the minor work has been done on speed yet, as the main goal of the project so far was to establish the right infrastructure to build upon. 

Here only a subset of benchmarks are present, see [`anagnorisis_core/benchmarks/README.md`](anagnorisis_core/benchmarks/README.md) for more information and over time tracking.

**Finding the files:**

| Regime | Time | µs/file | Est. @100,000 |
|---|---|---|---|
| uncached (cache empty) | 1.1280s | 2569.52 | 257.0s |
| cold (cache on disk) | 0.0133s | 30.19 | 3.0s |
| warm (cache in RAM) | 0.0041s | 9.27 | 0.9s |

**Searching:**

| Mode | Indexed | Query (constant) | Score cold | Score warm (avg 5) | Cold µs/file | Warm µs/file | Est. cold @100,000 | Est. warm @100,000 |
|---|---|---|---|---|---|---|---|---|
| `name` | 439/439 | 0.0s | 0.0082s | 0.0087s ±0.0002 | 18.57 | 19.72 | 1.9s | 2.0s |
| `semantic` | 439/439 | 0.3138s | 0.0130s | 0.0131s ±0.0013 | 29.56 | 29.77 | 3.3s | 3.3s |
| `metadata` | 439/439 | 0.3066s | 0.0175s | 0.0079s ±0.0007 | 39.84 | 18.00 | 4.3s | 2.1s |

**Building the index:**

| Media type | Files | Content s/file | Descriptions s/file |
|---|---|---|---|
| `audio` | 205 | 0.4039 | 0.4487 |
| `images` | 202 | 0.2312 | 0.4453 |
| `text` | 17 | 0.3308 | 1.7446 |
| `videos` | 15 | 1.9233 | 1.8479 |

| Phase | Total | s/file | Est. @100,000 |
|---|---|---|---|
| content | 163.97s | 0.3735 | 37,365s (10.4h) |
| descriptions | 239.31s | 0.5451 | 54,526s (15.1h) |
| **both, whole library** | — | — | **91,887s (25.5h)** |
| re-index, everything already cached | 0.011s | 0.025 ms | 2.5s |

Embedder load, measured once and excluded above: 13.41s. 

**Writing the descriptions:**

| Media type | s/file (mean) | median | min–max | n | All 100,000 of this type |
|---|---|---|---|---|---|
| `audio` | 21.41 | 20.80 | 18.93–23.48 | 10 | 594.7h |
| `images` | 15.52 | 15.47 | 14.72–16.57 | 10 | 431.2h |
| `text` | 7.74 | 7.10 | 0.00–16.30 | 10 | 214.9h |
| `videos` | 25.02 | 24.96 | 21.68–29.47 | 10 | 695.0h |

Descriptor load, once: 14.73s.


## Running from Docker
The preferred way to run the project is from Docker. This should be much more stable than running it from the local environment, especially on Windows.

1. Make sure that you have Docker installed. In case it is not go to [Docker installation page](https://www.docker.com/get-started/) and install it. 
2. Clone this repository:
    ```bash
    git clone https://github.com/volotat/Anagnorisis.git
    cd Anagnorisis
    ```
3. Create your configuration file from the provided example:
    ```bash
    cp docker-compose.override.example.yaml docker-compose.override.yaml
    ```
4. Open `docker-compose.override.yaml` in any text editor and replace the placeholder paths with your actual folder paths. For example:
    ```yaml
    volumes:
      # Project config (database, trained models, cache)
      - /home/user/Anagnorisis-config:/mnt/project_config

      # Your image folders:
      - /home/user/Photos:/mnt/media/images/Photos

      # Your music folders:
      - /home/user/Music:/mnt/media/music/Music

      # Your text folders:
      - /home/user/Documents:/mnt/media/text/Documents

      # Your video folders:
      - /home/user/Videos:/mnt/media/videos/Videos
    ```
    Each line follows the format: `/path/on/your/computer:/mnt/media/TYPE/LABEL`  
    - Use **absolute paths** (starting with `/` on Linux/Mac, or `C:/` on Windows).  
    - `TYPE` is one of: `images`, `music`, `text`, `videos`.  
    - `LABEL` is any name you choose — it will appear as a folder name in the app.  
    
    **Only the folders you list here will be accessible from inside the container.** No other folders on your system can be reached.

5. Launch the application:
    ```bash
    docker compose up -d
    ```
    Note: if you are using Docker Desktop you have to explicitly provide access to your data folders in the Docker settings. To do so, go to Docker Desktop settings, then to Resources -> File Sharing and add the paths to your data folders.
6. Access the application at http://localhost:5001 (or whichever port you configured) in your web browser.
7. To stop the application:
    ```bash
    docker compose down
    ```

Your configuration in `docker-compose.override.yaml` is preserved between restarts. You only need to edit it once.

### Multiple Media Folders Per Module

You can mount **as many folders as you need** for each media type. Each folder will appear as a separate top-level folder in the app's file browser. For example, to add multiple image sources:

```yaml
volumes:
  - /home/user/Anagnorisis-config:/mnt/project_config
  
  # Multiple image sources:
  - /home/user/Photos:/mnt/media/images/Photos
  - /media/external/DCIM:/mnt/media/images/Phone
  - /home/user/Screenshots:/mnt/media/images/Screenshots

  # Multiple music sources:
  - /home/user/Music/MyCollection:/mnt/media/music/MyCollection
  - /media/external/Vinyl:/mnt/media/music/Vinyl

  # ...
```

Inside the app, the Images module would show three top-level folders: `Photos`, `Phone`, and `Screenshots`, each containing the files from the corresponding folder on your computer. All search, sorting, and recommendation features work across all folders seamlessly.

### Running Multiple Instances

You can run several Anagnorisis instances simultaneously (e.g. for different family members) using separate configuration files. See the `instances/` folder for examples.

1. Copy an example and customize it:
    ```bash
    cp instances/example-personal.yaml instances/personal.yaml
    ```
2. Edit `instances/personal.yaml` with your paths, a unique port, and a unique container name.
3. Start and stop with the `-f` flag:
    ```bash
    docker compose -f docker-compose.yaml -f instances/personal.yaml up -d
    docker compose -f docker-compose.yaml -f instances/personal.yaml down
    ```

Each instance needs a **unique project name** (the `name` key at the top of the file), a **unique container name**, a **unique port**, and its **own project config folder** (for separate databases and trained models). You can run as many instances as your hardware supports.

## Initialization

To avoid issues with corrupted models being downloaded, **be patient while the application is initializing for the first time**. All models are quite large and might take some time to download depending on your internet connection speed. You can check the progress in the `logs/{CONTAINER_NAME}_log.txt` file that will appear in the project's root folder. The project UI will also show the initialization status, but  for now without download progress percentages. 

If for some reason the initialization process is interrupted (for example you stopped the container while models were being downloaded), upon the next start the application will check for corrupted models and try to re-download them automatically. If this does not help, please delete the `models` folder inside the project's root folder and start the application again. This will force the application to download all models from scratch. 

## Troubleshooting

In case you encounter an error like this:
```
ERROR: for {your container name} Cannot start service anagnorisis: error while creating mount source path '/path/to/config': chown /path/to/config: operation not permitted
```

You have to create the folder specified as your project config mount target (the path before `:/mnt/project_config` in your `docker-compose.override.yaml`) manually on your host machine. Docker sometimes cannot create such folders by itself due to permission issues.

## Additional notes for installation
The Docker image (Python dependencies, PyTorch with CUDA runtime, system libraries) takes approximately 8 GB of disk space after building. On first startup the application downloads the required ML models that would take roughly 14 GB, most of it the descriptor model. If you use the project heavily with active use of external modules, their caches can grow to several additional gigabytes. As a rough total estimate, budget around 20-25 GB of free disk space before starting.

For best user experience I would recommend running the project with relatively modern Nvidia GPU with at least 8Gb of VRAM and 32Gb of RAM. At least this is the configuration I am using myself. However, the project should be able to run on lower configurations, but performance might be poor especially without CUDA-friendly GPU. Note that CPU-only mode might be significantly slower.

After initializing the project, you will find new `database` folder inside of the project config folder you specified. In this folder project's database, migrations, models and configuration file will be stored. After running the project for the first time, the `database/project.db` file will be created. That DB will store your preferences, that will be used later to fine-tune evaluation models. Try to make backups of this file from time to time, as it contains all of your preferences, and some additional data, such as playback history.

If you have a lot of data in your data folder, for the first time hash cache and embedding cache will be gathered. Please be patient, as it may take a while. The percentage of the progress will be shown in the status bar.

The project requires GPU to run properly. When running the project inside the Docker container, make sure that `NVIDIA Container Toolkit` is installed for Linux and `WSL2` for Windows.

It is **highly preferred** to keep both `project_config` (where the DB and the persistent cache are stored) and `models` folders on SSD, instead of HDD for much more responsive and snappy experience.

## Automatic Updates

Anagnorisis includes a safe host-side updater at [`scripts/auto_update.sh`](scripts/auto_update.sh). It is completely **off by default**. Nothing updates automatically unless you run the script manually or enable a schedule on your server.

**What it does safely:**
- Checks both the main Anagnorisis repository and any external modules cloned into `modules/<ModuleName>/` for new commits on their tracked branch, pulling with `git pull --ff-only` (refuses to overwrite uncommitted tracked edits and never touches your gitignored configs, models, or logs).
- Builds the updated Docker image **while the running container keeps serving**, so downtime is only a few seconds during the final restart.
- Queries the container's loopback-only `/internal/status` endpoint and **waits until important work finishes** before restarting:
  - Model training (`Train: ...`)
  - Database / memory migrations and CSV imports
  - External module crawls and YouTube/WebSearch imports
  - Active HLS video playback streams
  - Any currently running GPU indexing/describing batch
  - *(If the server is still busy after `--wait-timeout`, 30 minutes by default, it leaves the new image built and retries on the next run instead of interrupting active work.)*
- Takes an online SQLite backup of `project.db` (keeping the last 3 pre-update backups under `<project_config>/database/backups/`) before swapping the container.
- Verifies the updated container finishes initializing cleanly; if it fails to boot, it **automatically rolls back** all updated git repositories and restores the previous Docker image (`anagnorisis:rollback`).

#### Option A: Run manually whenever you want to update

```bash
./scripts/auto_update.sh
```

Useful flags: `./scripts/auto_update.sh --dry-run` (check what would update without making changes), `--force` (skip the idle wait and rebuild immediately), `--no-modules` (only check the main repository), or `--branch <name>`.

#### Option B: Automatic updates via `cron`

Enable automatic checks every 15 minutes with a single command (no `sudo` required):

```bash
./scripts/auto_update.sh --install-cron
```

*(Pass a custom interval in minutes if you like, e.g. `./scripts/auto_update.sh --install-cron 30`.)*

Check update logs at any time:
```bash
tail -n 50 logs/autoupdate.log
```

To turn automatic updates off again:
```bash
./scripts/auto_update.sh --uninstall-cron
```

*(If you prefer editing `crontab -e` manually, `--install-cron` simply adds one line: `*/15 * * * * "/path/to/Anagnorisis/scripts/auto_update.sh" >> "/path/to/Anagnorisis/logs/autoupdate.log" 2>&1`.)*

## Modules

The application is built around a module system. Each module is a self-contained folder inside `modules/` that adds support for a new data type or functionality. Modules are **auto-discovered at startup** — dropping a module folder in and restarting is all that is needed to activate it.

Built-in modules: **Images**, **Music**, **Text**, **Videos**, **Train** (evaluator training UI).

### Installing an external module

External modules can be installed by cloning their repository directly into the `modules/` folder:

```bash
cd modules
git clone <module-repo-url>
```

Then rebuild and restart the container:

```bash
docker compose up -d --build
```

### Available external modules

| Module | Description | Status |
|--------|-------------|--------|
| [WebSearch](https://github.com/volotat/WebSearch) | Crawls and indexes websites, enabling semantic search and preference-based ranking over web content. | experimental |
| [YouTube](https://github.com/volotat/YouTube) | Treats YouTube as CDN leaving search and recommendations to Anagnorisis local algorithms. | experimental |

### Building your own module

See [`modules/_module_template/`](modules/_module_template/) for a fully documented reference implementation.


## Security notes

Anagnorisis should now be safe to run on localhost or share on a trusted local network (LAN). Out of the box it enforces account-based authentication (Argon2id passwords, revocable server-side sessions, CSRF protection, and login rate limiting), single-use 24-hour admin invite links with no public self-registration, read-only non-admin accounts that start with zero folder access until explicitly granted by an admin, same-origin WebSocket protection, unified path-traversal/symlink checks, and a non-root Docker container with read-only application code.

By default, `docker-compose.override.yaml` binds the app to `127.0.0.1:5001:5001` (accessible only on the host machine). When sharing on your LAN:

- **Recommended (HTTPS):** Keep the app bound to `127.0.0.1:5001:5001` and place a TLS 1.3 reverse proxy (such as Caddy or Nginx) in front of it so passwords, invite links, and session cookies are encrypted in transit. Set `ANAGNORISIS_HTTPS=true`, `ANAGNORISIS_PROXY_HOPS=1`, and a persistent random `ANAGNORISIS_SECRET_KEY` in `docker-compose.override.yaml` (see `docker-compose.override.example.yaml`).
- **Simple home LAN (plain HTTP):** You can change the port binding in `docker-compose.override.yaml` to `0.0.0.0:5001:5001`, keeping in mind that traffic on the local network will not be encrypted without HTTPS.
- **Public internet:** Exposing the service directly to the open internet is still not recommended unless you know what you are doing. Prefer accessing your homelab remotely through a private VPN such as Tailscale or WireGuard (or a properly configured HTTPS reverse proxy).

The public internet access still requires much stronger security audit that has NOT been done so far. However, if you are able to perform such audit yourself (with special emphasis on agentic penetration tests) and fix everything that needed, you can always share your instance with the world with services like [ngrok](https://ngrok.com/) or [cloudflare tunnel](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/).



## Models
The project runs two models:

[jinaai/jina-embeddings-v5-omni-small](https://huggingface.co/jinaai/jina-embeddings-v5-omni-small) — **the embedding model**. One model for every kind of content: text, images, audio and video all land in a single shared vector space. This replaced the three separate models the project used before (CLAP for audio, SigLIP for images, Qwen3 for text), each of which had its own incompatible space.

[google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) — **the descriptor model**, which writes a natural-language description of a file. It reads images, audio, video and text. That description is what metadata search indexes and what a data server publishes about a file in its `.meta` sidecar.

All models are downloaded automatically when the project is started for the first time. This might take some time depending on the internet connection. You can see the progress inside `logs/anagnorisis-app_log.txt` file that will appear in the project's root folder if you run the project from the Docker container.

## Contributions
This project prioritizes issues and discussions over the direct PR's. While you still can submit your PR, I will only deal with it when I have enough mental capacity to do so and it happens quite rarely. Usually the code is already updated quite far by this time, so your PR might simply be outdated by then. So please, tell me your ideas, thoughts and concerns in the "Discussions" and I will try to take them into account when developing the project.

## Acknowledgments
The project uses [Flask](https://flask.palletsprojects.com/) libraries for backend and [Bulma](https://bulma.io/) as frontend CSS framework. For all ML-related stuff [Transformers](https://github.com/huggingface/transformers) and [PyTorch](https://pytorch.org/) are used. This is the main technological stack, however there are more libraries used for specific purposes.

**Huge thanks to [Dystrio](https://huggingface.co/dystrio) for optimizing the MiniCPM-o-4_5 model (used in the early days of the project) specifically for the Anagnorisis project.**

## Wiki
The project has its own wiki that is integrated into the project itself, you might access it by running the project, or simply reading it as markdown files.

Here is some pages that might be interesting for you:  
[Change history](wiki/change_history.md)  
[Philosophy](wiki/philosophy.md)  
[Music](wiki/music.md)  
[Images](wiki/images.md)  
[Roadmap](wiki/roadmap.md)

---------------	
In memory of [Josh Greenberg](https://variety.com/2015/digital/news/grooveshark-josh-greenberg-dead-1201544107/) - one of the creators of Grooveshark. Long gone music service that had the best music recommendation system I've ever seen. 
