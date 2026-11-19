from SoccerNet.Downloader import SoccerNetDownloader

dl = SoccerNetDownloader(LocalDirectory="data/SoccerNetGS")
dl.downloadDataTask(task="gamestate-2024", split=["valid"])