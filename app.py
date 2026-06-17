from ilya import create_app


app = create_app()


if __name__ == "__main__":
    settings = app.extensions["ilya_services"]["config"]
    app.run(host=settings.host, port=settings.port, debug=settings.debug, use_reloader=False)

