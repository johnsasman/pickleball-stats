// Public settings. The Client ID is not a secret: Google only accepts it from the origins listed in the Cloud console.
export const CONFIG = {
  googleClientId: '314725723590-h8p2ojjoqjp77n820r3aih271cecnqm9.apps.googleusercontent.com',
  // drive.file: create and update the app's own files. drive.readonly: read the match files Colab writes and the videos.
  scopes: 'https://www.googleapis.com/auth/drive.file https://www.googleapis.com/auth/drive.readonly',
  rootFolder: 'Pickleball',
};
