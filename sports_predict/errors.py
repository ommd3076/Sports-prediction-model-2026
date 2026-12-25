"""Exceptions with messages that are safe to show to users."""


class AppError(Exception):
    """Base class. `status` is the HTTP status; `message` is shown to the user."""

    status = 500
    message = "Something went wrong."

    def __init__(self, message=None):
        super().__init__(message or self.message)
        if message:
            self.message = message


class ValidationError(AppError):
    status = 400
    message = "The request is not valid."


class NotFoundError(AppError):
    status = 404
    message = "Not found."


class ConflictError(AppError):
    status = 409
    message = "The request conflicts with existing data."


class PayloadTooLargeError(AppError):
    status = 413
    message = "The request body is too large."


class UnsupportedMediaError(AppError):
    status = 415
    message = "Send the request as application/json."


class ModelUnavailableError(AppError):
    status = 503
    message = "No model is available for this sport."


class ArtefactError(ModelUnavailableError):
    """A stored model file failed a check. Logged in detail, shown generically."""

    message = "The model file could not be loaded. Retrain it with the train command."


class TrainingError(AppError):
    status = 400
    message = "Training could not start with this data."
