class PlaylistManager {
    constructor(audioPlayer, playlistElement, song_cover_image_element, song_label_element, socket) {
        this.audioPlayer = audioPlayer;
        this.playlistElement = playlistElement;
        this.song_cover_image_element = song_cover_image_element;
        this.song_label_element = song_label_element;
        this.socket = socket;
        this.playlist = [];
        this.currentSongIndex = 0;
        this.DEFAULT_COVER_IMAGE = "/static/images/128x128.png";
        this.isPlaying = false;
        this.MAX_SONGS_SHOWN = 30;
        this.songControlPanel = null; // This is the SongControlPanel instance, it should be setted up by the main script
    }

    updatePlaylistPanel() {
        // Use a starting index (for display) and slice your playlist
        let startIndex = Math.max(this.currentSongIndex - parseInt(this.MAX_SONGS_SHOWN / 2), 0);
        let playlistShown = this.playlist.slice(startIndex, startIndex + this.MAX_SONGS_SHOWN);

        const fragment = document.createDocumentFragment();
        playlistShown.forEach((item, index) => {
          // Get the song's real position in the full playlist
          let globalIndex = startIndex + index;

          const link = document.createElement('a');
          link.className = 'panel-block' + (globalIndex === this.currentSongIndex ? ' is-active' : '');
          link.dataset.path = item.file_path;
          link.dataset.index = String(globalIndex);

          const iconSpan = document.createElement('span');
          iconSpan.className = 'panel-icon is-size-7';
          const icon = document.createElement('i');
          icon.className = 'fas fa-music';
          icon.setAttribute('aria-hidden', 'true');
          iconSpan.appendChild(icon);

          link.appendChild(iconSpan);
          link.appendChild(document.createTextNode(item.base_name));
          fragment.appendChild(link);
        });

        // Show how many songs are left if truncated
        if (this.playlist.length - startIndex - this.MAX_SONGS_SHOWN > 0) {
          const more = document.createElement('a');
          more.className = 'panel-block';
          more.textContent = `${this.playlist.length - startIndex - this.MAX_SONGS_SHOWN} more songs...`;
          fragment.appendChild(more);
        }

        // Insert the safely constructed DOM nodes into the panel
        this.playlistElement.empty().append(fragment);

        // Add click event for each panel-block
        this.playlistElement.find('.panel-block').on('click', (event) => {
          console.log('clicked');
          // Parse the global index of the clicked song
          const rawIndex = $(event.currentTarget).attr('data-index');
          if (rawIndex === undefined) return;

          let clickedIndex = parseInt(rawIndex, 10);
          this.playSongAtIndex(clickedIndex);
        });
    }

    setPlaylist(all_files_paths){
        this.playlist = all_files_paths;
        this.playlist = this.playlist.map((item) => {
            return {
              file_path: item,
              base_name: item.split('/').pop()
            };
        });
        
        this.currentSongIndex = 0;
        this.updatePlaylistPanel();

        // Save playlist to localStorage
        localStorage.setItem("music_page_playlist", JSON.stringify(all_files_paths));
        localStorage.setItem("music_page_current_song_index", this.currentSongIndex);
    }
    
    playSongAtIndex(index = 0) {
        this.currentSongIndex = index;
        const currentSong = this.playlist[this.currentSongIndex];
        this.audioPlayer.src = '/files/' + currentSong.file_path;
        this.audioPlayer.play();
        this.isPlaying = true;
        this.songControlPanel.updateSongInfo(currentSong);
        this.updatePlaylistPanel();

        // Notify grid to highlight the currently playing song
        $(document).trigger('music:playing', [currentSong.file_path]);

        // Save current song hash and play time to localStorage
        localStorage.setItem("music_page_current_song_index", this.currentSongIndex);
    }

    clearPlaylist(){
        this.playlist = [];
        this.currentSongIndex = 0;
        this.updatePlaylistPanel();

        // Remove current song hash and play time from localStorage
        localStorage.removeItem("music_page_playlist");
        localStorage.removeItem("music_page_current_song_index");
    }
    
    nextSong(){
        if(this.playlist.length == 0) return;
        this.playSongAtIndex((this.currentSongIndex + 1) % this.playlist.length);
    }

    previousSong(){
        if(this.playlist.length == 0) return;
        this.playSongAtIndex((this.currentSongIndex - 1 + this.playlist.length) % this.playlist.length);
    }

    pauseSong(){
        this.audioPlayer.pause();
        this.isPlaying = false;

        localStorage.setItem("music_page_is_playing", 'paused'); // Save playback status
    }

    playSong(){
        if (this.audioPlayer.getAttribute("src") == null) {
           this.playSongAtIndex(0);
           return;
        }

        this.audioPlayer.play();
        this.isPlaying = true;

        localStorage.setItem("music_page_is_playing", 'playing'); // Save playback
    }

    togglePlay(){
        if(this.isPlaying) {
            this.pauseSong();
        }
        else {
            this.playSong()
        }
    }
}

export default PlaylistManager;